/*
 * x264 wrapper for RL-RC-DoT.
 * Exposes encoder statistics (global + per-MB) and allows per-frame
 * delta-QP map injection via a patched libx264.
 */
#include <stdio.h>
#include <stdlib.h>
#include <stdarg.h>
#include <string.h>
#include <math.h>
#include <stdint.h>
#include <pthread.h>

#include "x264.h"

/* internal x264 headers */
#include "common/common.h"
#include "common/frame.h"
#include "encoder/ratecontrol.h"

/* common.h redefines public API names to 8-bit template symbols (x264_8_*),
 * but the installed shared lib exports the standard names via x264.h glue.
 * Restore the public names so we link against libx264.so correctly. */
#undef x264_encoder_open
#undef x264_encoder_encode
#undef x264_encoder_close
#undef x264_encoder_delayed_frames
#define x264_encoder_open   x264_encoder_glue2(x264_encoder_open_, X264_BUILD)
#define x264_encoder_encode x264_encoder_encode
#define x264_encoder_close  x264_encoder_close
#define x264_encoder_delayed_frames x264_encoder_delayed_frames

#define RLXD_MAX_RES 16

typedef struct
{
    /* global stats for the most recently ENCODED frame (output of x264) */
    float qp_current;        /* h->fdec->f_qp_avg_pic (average frame QP) */
    int   frame_type;        /* X264_TYPE_* of encoded frame */
    int   frame_size;        /* total bits of encoded frame */
    float psnr;              /* PSNR of encoded frame */
    float ssim;              /* SSIM of encoded frame */
    float pct_i;             /* % I-type macroblocks */
    float pct_p;             /* % P-type macroblocks */
    float pct_skip;          /* % skip macroblocks */
    float pct_bits_mv;       /* % bits for motion vectors */
    float pct_bits_coef;     /* % bits for DCT coefficients */
    int   i_frame_count;     /* number of frames encoded so far (coded order) */

    /* lookahead stats for the NEXT frame to be encoded */
    int   next_frame_type;   /* X264_TYPE_* of next frame */
    float next_qp;           /* QP that x264 would assign to the next frame */
    float next_complexity;   /* x264 i_satd of next frame (frame complexity) */

    /* request context */
    int   target_bitrate;    /* target kbps (param.rc.i_bitrate) */
    float bitrate_error;     /* log(avg_bitrate / target_bitrate) so far */

    /* per-MB lookahead statistics (mbtree) for the NEXT frame */
    int   mb_width, mb_height;
    float *energy;           /* i_intra_cost per MB */
    float *intra_cost;       /* lowres_costs[0][0] (alias of energy in x264, kept separate) */
    float *propagate_cost;   /* i_propagate_cost per MB */
    float *inv_qscale;       /* i_inv_qscale_factor per MB */

    /* per-MB QP offsets actually applied to the last ENCODED frame
     * (x264 native AQ/MB-tree when hook inactive, agent map when active) */
    float qp_frame;          /* base frame QP (i_qpplus1 - 1) */
    float *qp_map;           /* f_qp_offset per MB, mb_width*mb_height */
} rlxd_stats_t;

/* minimal mirror of the beginning of x264's ratecontrol struct, so we can
 * peek at qp_novbv without including ratecontrol.c internals. */
typedef struct rlxd_ratecontrol_mirror_t
{
    int b_abr;
    int b_2pass;
    int b_vbv;
    int b_vbv_min_rate;
    double fps;
    double bitrate;
    double rate_tolerance;
    double qcompress;
    int nmb;
    int qp_constant[3];
    void *rce;
    float qpm;
    float qpa_rc;
    float qpa_rc_prev;
    int   qpa_aq;
    int   qpa_aq_prev;
    float qp_novbv;
} rlxd_ratecontrol_mirror_t;

typedef struct
{
    x264_t *enc;
    x264_param_t param;
    int width, height;
    int mb_width, mb_height;
    rlxd_stats_t stats;
    float *delta_qp;              /* per-MB delta-QP map (mb_width*mb_height) */
    uint8_t *recon;               /* reconstructed frame buffer (I420) */
    int   recon_ready;            /* set by post hook when recon was copied */
    int   frame_count;            /* number of *coded* (output) frames */
    int   feed_count;             /* number of frames fed (PTS / input index) */
    int64_t total_bits;           /* cumulative output bits */
    double start_fps;
    int (*decision_callback)(void *, const rlxd_stats_t *);
    void *decision_context;
    int decision_failed;
    int   hook_active;            /* 1 = agent overwrites per-MB qp offsets
                                   * 0 = vanilla x264 (native AQ/MB-tree) */
    float last_qp_by_type[3];     /* last encoded QP per type (0=I,1=P,2=B),
                                   * robust seed for the next frame's QP */
    const float *qp_offset_src;   /* fenc->f_qp_offset of the in-flight frame,
                                   * stashed in pre-hook, read in post-hook */
} rlxd_t;

/* map an x264 frame type to I/P/B index 0/1/2 */
static int rlxd_type_index( int t )
{
    if( t == X264_TYPE_B || t == X264_TYPE_BREF ) return 2;
    if( t == X264_TYPE_P ) return 1;
    /* AUTO (not yet committed): in our no-B-frame setup the default type is P,
     * so estimate its QP from the running P-frame QP. Explicit I/IDR/KEYFRAME
     * (committed keyframes) -> index 0. */
    return ( t == X264_TYPE_AUTO ) ? 1 : 0;
}

/* ---- globals used by the libx264 hook ---- */
/* Each Gym environment has a pump thread. A paused training callback must not
 * lose its encoder owner when validation encodes on a different pump thread. */
static __thread rlxd_t *g_rlxd = NULL;

/* Silent log callback so i_log_level can stay at X264_LOG_INFO; x264 silently
 * disables analyse.b_psnr and analyse.b_ssim whenever i_log_level < LOG_INFO
 * (encoder/encoder.c:1182). */
static void rlxd_log_noop( void *p_unused, int i_level, const char *psz_fmt, va_list arg )
{
    (void)p_unused;
    (void)i_level;
    (void)psz_fmt;
    (void)arg;
}

static float rlxd_avg_bitrate( rlxd_t *r )
{
    /* approximate running average bitrate in kbps */
    if( r->frame_count <= 0 || r->param.i_fps_num <= 0 )
        return 0.f;
    double seconds = (double)r->frame_count * r->param.i_fps_den / r->param.i_fps_num;
    if( seconds <= 0 ) return 0.f;
    return (float)( r->total_bits / 1000.0 / seconds );
}

/* hook called after frame rate control and before macroblock coding,
 * allowing us to overwrite the per-MB qp offsets with the agent's delta map. */
void rlxd_pre_encode_hook( x264_t *h )
{
    rlxd_t *r = g_rlxd;
    if( !r || !h || !h->fenc || !r->delta_qp )
        return;
    x264_frame_t *fenc = h->fenc;
    /* This hook is AFTER ratecontrol_start, BEFORE macroblock coding.
     * Observe the actual analysed picture, never a guessed lookahead queue. */
    rlxd_stats_t *s = &r->stats;
    s->mb_width = r->mb_width; s->mb_height = r->mb_height;
    s->next_frame_type = fenc->i_type;
    s->next_qp = (float)x264_ratecontrol_qp(h);
    /* ratecontrol_start -> rc_analyse_slice stores the selected SATD on fdec,
     * not fenc. Read the already computed value; never rerun RC analysis. */
    s->next_complexity = h->fdec ? (float)h->fdec->i_satd : 0.f;
    s->i_frame_count = r->frame_count;
    s->bitrate_error = (r->frame_count && r->param.rc.i_bitrate) ?
        logf(rlxd_avg_bitrate(r) / r->param.rc.i_bitrate) : 0.f;
    int nm = r->mb_width * r->mb_height;
    extern void x264_rl_energy_map(x264_t *, x264_frame_t *, float *);
    x264_rl_energy_map(h, fenc, s->energy);
    for( int i = 0; i < nm; i++ )
    {
        s->intra_cost[i] = fenc->i_intra_cost ? fenc->i_intra_cost[i] : 0.f;
        s->propagate_cost[i] = fenc->i_propagate_cost ? fenc->i_propagate_cost[i] : 0.f;
        s->inv_qscale[i] = fenc->i_inv_qscale_factor ? fenc->i_inv_qscale_factor[i] : 0.f;
    }
    if( r->decision_callback && !r->decision_failed &&
        !r->decision_callback(r->decision_context, s) ) r->decision_failed = 1;
    /* stash the offset-array pointer unconditionally: adaptive quant has
     * already filled it by this point (encoder.c:3417 runs before our hook),
     * so the post-hook can capture the map actually used for this frame. */
    r->qp_offset_src = fenc->f_qp_offset;
    if( !r->hook_active )
        return;                    /* vanilla x264: keep native AQ/MB-tree offsets */
    int n = r->mb_width * r->mb_height;
    if( !fenc->f_qp_offset )
        return;
    /* overwrite x264's per-MB qp offsets with the agent's delta map
     * (already upsampled to mb_width x mb_height). */
    for( int i = 0; i < n; i++ )
        fenc->f_qp_offset[i] = r->delta_qp[i];
}

/* hook called after a frame has been encoded and stats are available.
 * h->stat.frame now holds the just-encoded frame's stats. We also snapshot the
 * lookahead stats of the NEXT frame here (still inside x264's call stack, so
 * the lookahead list is stable) to avoid racing with the lookahead thread. */
void rlxd_post_encode_hook( x264_t *h )
{
    /* g_rlxd is temporally bound to the encoder currently inside
     * rlxd_encode/rlxd_flush, so this always resolves to the right owner. */
    rlxd_t *r = g_rlxd;
    if( !r || !h )
        return;
    rlxd_stats_t *s = &r->stats;

    int total_mb = r->mb_width * r->mb_height;
    if( total_mb <= 0 ) return;

    s->i_frame_count = r->frame_count;
    if( h->fdec )
    {
        s->frame_type = h->fdec->i_type;
        s->qp_current = h->fdec->f_qp_avg_rc;
        s->qp_frame = (float)( h->fdec->i_qpplus1 - 1 );
    }
    /* capture the per-MB qp offsets actually applied to this frame (x264
     * native AQ/MB-tree or the agent's map, depending on hook_active). */
    if( s->qp_map && r->qp_offset_src )
        memcpy( s->qp_map, r->qp_offset_src, total_mb * sizeof(float) );
    /* PSNR from luma SSD (Y plane = index 0). Hook now runs AFTER x264 fills
     * i_ssd / f_ssim, so these should be valid. Fallback: compute from planes. */
    if( h->stat.frame.i_ssd[0] > 0 )
    {
        double mse = (double)h->stat.frame.i_ssd[0] /
                     (255.0*255.0 * (double)(r->width * r->height));
        if( mse <= 1e-10 ) s->psnr = 100.f;
        else s->psnr = (float)(-10.0 * log10( mse ));
    }
    else if( h->fenc && h->fenc->plane[0] && h->fdec && h->fdec->plane[0] )
    {
        /* Fallback SSD over luma when i_ssd was not populated. */
        double sse = 0.0;
        int w = r->width, hh = r->height;
        int ls_e = h->fenc->i_stride[0], ls_d = h->fdec->i_stride[0];
        for( int y = 0; y < hh; y++ )
        {
            const pixel *pe = h->fenc->plane[0] + (size_t)y * ls_e;
            const pixel *pd = h->fdec->plane[0] + (size_t)y * ls_d;
            for( int x = 0; x < w; x++ )
            {
                double d = (double)pe[x] - (double)pd[x];
                sse += d * d;
            }
        }
        double mse = sse / (255.0*255.0 * (double)(w * hh));
        if( mse <= 1e-10 ) s->psnr = 100.f;
        else s->psnr = (float)(-10.0 * log10( mse ));
    }
    else
        s->psnr = 0.f;
    s->ssim = 0.f;
    if( h->stat.frame.i_ssim_cnt > 0 )
        s->ssim = (float)( h->stat.frame.f_ssim / h->stat.frame.i_ssim_cnt );

    s->pct_i    = (float)h->stat.frame.i_mb_count_i    / total_mb;
    s->pct_p    = (float)h->stat.frame.i_mb_count_p    / total_mb;
    s->pct_skip = (float)h->stat.frame.i_mb_count_skip / total_mb;

    int mv   = h->stat.frame.i_mv_bits;
    int tex  = h->stat.frame.i_tex_bits;
    int tot  = mv + tex + 1;
    s->pct_bits_mv   = (float)mv / tot;
    s->pct_bits_coef = (float)tex / tot;

    s->target_bitrate = h->param.rc.i_bitrate;
    float avg = rlxd_avg_bitrate( r );
    if( s->target_bitrate > 0 && avg > 0 )
        s->bitrate_error = logf( avg / s->target_bitrate );
    else
        s->bitrate_error = 0.f;

    /* --- copy reconstructed frame to output buffer for Python ---
     * x264 stores I420 input internally as NV12 (i_plane=2): Y in plane[0],
     * interleaved UV in plane[1]. We deinterleave chroma into planar I420. */
    if( r->recon && h->fdec && h->fdec->plane[0] )
    {
        int w = r->width, hh = r->height;
        uint8_t *dy = r->recon;
        uint8_t *du = r->recon + w * hh;
        uint8_t *dv = du + w * hh / 4;
        int ls = h->fdec->i_stride[0];
        if( h->fdec->i_plane == 2 && h->fdec->plane[1] )
        {
            int cs = h->fdec->i_stride[1];
            if( ls >= w && ls < 8192 && cs >= w && cs < 8192 )
            {
                for( int y = 0; y < hh; y++ )
                    memcpy( dy + y * w, h->fdec->plane[0] + (size_t)y * ls, w );
                /* deinterleave NV12 chroma */
                for( int y = 0; y < hh/2; y++ )
                {
                    const uint8_t *uv = h->fdec->plane[1] + (size_t)y * cs;
                    for( int x = 0; x < w/2; x++ )
                    {
                        du[y*(w/2)+x] = uv[2*x];
                        dv[y*(w/2)+x] = uv[2*x+1];
                    }
                }
                r->recon_ready = 1;
            }
        }
        else if( h->fdec->i_plane >= 3 && h->fdec->plane[1] && h->fdec->plane[2] )
        {
            int cs1 = h->fdec->i_stride[1], cs2 = h->fdec->i_stride[2];
            if( ls >= w && ls < 8192 && cs1 >= w/2 && cs2 >= w/2 )
            {
                for( int y = 0; y < hh; y++ )
                    memcpy( dy + y * w, h->fdec->plane[0] + (size_t)y * ls, w );
                for( int y = 0; y < hh/2; y++ )
                {
                    memcpy( du + y*(w/2), h->fdec->plane[1] + (size_t)y*cs1, w/2 );
                    memcpy( dv + y*(w/2), h->fdec->plane[2] + (size_t)y*cs2, w/2 );
                }
                r->recon_ready = 1;
            }
        }
    }
}

/* ----------------- public API ----------------- */

rlxd_t *rlxd_open( int width, int height, int fps_num, int fps_den,
                   int bitrate_kbps, const char *preset )
{
    rlxd_t *r = calloc( 1, sizeof(*r) );
    if( !r ) return NULL;

    x264_param_default_preset( &r->param, preset ? preset : "medium", NULL );
    r->param.i_width  = width;
    r->param.i_height = height;
    r->param.i_fps_num = fps_num;
    r->param.i_fps_den = fps_den;
    r->param.rc.i_bitrate = bitrate_kbps;
    r->param.rc.i_rc_method = X264_RC_ABR;
    /* match paper: lookahead 10 frames for statistics extraction */
    r->param.i_sync_lookahead = 0;   /* synchronous lookahead: analysis runs in
                                      * the calling thread so the next frame in
                                      * look->next is already analysed (type
                                      * decided, i_satd set) by the post-hook */
    r->param.rc.i_lookahead   = 10;
    /* enable mbtree so per-MB stats are computed */
    r->param.rc.b_mb_tree = 1;
    /* we need per-MB qp offsets */
    r->param.rc.i_aq_mode = X264_AQ_VARIANCE;
    r->param.rc.f_aq_strength = 1.0;
    r->param.i_csp = X264_CSP_I420;
    r->param.b_full_recon = 1;
    r->param.pf_log = rlxd_log_noop;
    r->param.i_log_level = X264_LOG_INFO;
    /* we need PSNR / SSIM for the state */
    r->param.analyse.b_psnr = 1;
    r->param.analyse.b_ssim = 1;
    /* single-threaded so that frame N is output on the (N+delay)-th call in a
     * deterministic, stream-like fashion; multi-threading deadlocks the
     * lookahead when frames are fed one-by-one interactively. */
    r->param.i_threads = 1;
    r->param.b_sliced_threads = 0;
    r->param.i_lookahead_threads = 1;
    /* no B-frames: keeps coded order == display order, one output per input
     * after the lookahead fills. */
    r->param.i_bframe = 0;

    if( x264_param_apply_profile( &r->param, "high" ) < 0 )
    {
        free( r );
        return NULL;
    }

    r->enc = x264_encoder_open( &r->param );
    if( !r->enc )
    {
        free( r );
        return NULL;
    }

    r->width  = width;
    r->height = height;
    r->mb_width  = (width + 15) / 16;
    r->mb_height = (height + 15) / 16;
    int n = r->mb_width * r->mb_height;
    r->stats.energy         = calloc( n, sizeof(float) );
    r->stats.intra_cost     = calloc( n, sizeof(float) );
    r->stats.propagate_cost = calloc( n, sizeof(float) );
    r->stats.inv_qscale     = calloc( n, sizeof(float) );
    r->stats.qp_map         = calloc( n, sizeof(float) );
    r->delta_qp             = calloc( n, sizeof(float) );
    r->recon                = calloc( width * height * 3 / 2, 1 );
    r->recon_ready          = 0;
    r->feed_count           = 0;
    r->start_fps = (double)fps_num / fps_den;
    r->hook_active = 1;                 /* default: agent controls QP */
    for( int i = 0; i < 3; i++ )
        r->last_qp_by_type[i] = 0.f;
    return r;
}

/* push one I420 frame; returns 1 if a frame was output, 0 if buffered, <0 on error */
int rlxd_encode( rlxd_t *r, const uint8_t *yuv, uint8_t *out_bs, int out_cap,
                 rlxd_stats_t *stats_out )
{
    x264_picture_t pic_in, pic_out;
    x264_picture_init( &pic_in );
    x264_picture_init( &pic_out );

    int w = r->width, h = r->height;
    pic_in.img.i_csp = X264_CSP_I420;
    pic_in.img.i_plane = 3;
    pic_in.img.plane[0] = (uint8_t*)yuv;
    pic_in.img.i_stride[0] = w;
    pic_in.img.plane[1] = (uint8_t*)(yuv + w*h);
    pic_in.img.i_stride[1] = w/2;
    pic_in.img.plane[2] = (uint8_t*)(yuv + w*h + w*h/4);
    pic_in.img.i_stride[2] = w/2;
    /* PTS must track *fed* frames, not coded count: during lookahead fill
     * frame_count stays 0 and reusing it collapses every input to pts=0. */
    pic_in.i_pts = r->feed_count;
    r->feed_count++;

    x264_nal_t *nals;
    int i_nals;
    /* bind the global hook target to THIS encoder for the duration of the
     * encode call (encoding is single-threaded/serial, so no race). x264's
     * internal x264_t* passed to the hooks is not the same pointer we hold,
     * so handle-matching is unreliable; temporal binding is exact. */
    g_rlxd = r;
    int sz = x264_encoder_encode( r->enc, &nals, &i_nals, &pic_in, &pic_out );
    if( sz < 0 )
        return -1;

    int written = 0;
    for( int i = 0; i < i_nals; i++ )
    {
        if( written + nals[i].i_payload <= out_cap )
        {
            memcpy( out_bs + written, nals[i].p_payload, nals[i].i_payload );
            written += nals[i].i_payload;
        }
    }
    if( sz > 0 )
    {
        r->frame_count++;
        r->total_bits += (int64_t)sz * 8;
        r->stats.frame_size = sz * 8;   /* bits of this coded frame */
        if( r->stats.ssim <= 0.f && pic_out.prop.f_ssim > 0.0 )
            r->stats.ssim = (float)pic_out.prop.f_ssim;
        r->stats.bitrate_error = logf(rlxd_avg_bitrate(r) / r->param.rc.i_bitrate);
    }

    /* stats (encoded frame + next-frame lookahead) were captured by the
     * post-encode hook inside x264's call stack; just copy them out. */
    if( stats_out )
        *stats_out = r->stats;
    return r->decision_failed ? -2 : (sz > 0 ? 1 : 0);
}

/* flush ONE delayed frame; returns 1 if a frame was output, 0 when drained */
int rlxd_flush( rlxd_t *r, uint8_t *out_bs, int out_cap, rlxd_stats_t *stats_out )
{
    if( !x264_encoder_delayed_frames( r->enc ) )
        return 0;
    x264_nal_t *nals;
    int i_nals;
    x264_picture_t pic_out;
    x264_picture_init( &pic_out );
    g_rlxd = r;
    int sz = x264_encoder_encode( r->enc, &nals, &i_nals, NULL, &pic_out );
    if( sz < 0 )
        return -1;
    int written = 0;
    for( int i = 0; i < i_nals; i++ )
    {
        if( written + nals[i].i_payload <= out_cap )
        {
            memcpy( out_bs + written, nals[i].p_payload, nals[i].i_payload );
            written += nals[i].i_payload;
        }
    }
    if( sz > 0 )
    {
        r->frame_count++;
        r->total_bits += (int64_t)sz * 8;
        r->stats.frame_size = sz * 8;
        if( r->stats.ssim <= 0.f && pic_out.prop.f_ssim > 0.0 )
            r->stats.ssim = (float)pic_out.prop.f_ssim;
        r->stats.bitrate_error = logf(rlxd_avg_bitrate(r) / r->param.rc.i_bitrate);
        if( stats_out )
            *stats_out = r->stats;
    }
    return r->decision_failed ? -2 : (sz > 0 ? 1 : 0);
}

/* set delta-QP map (already upsampled to mb_width x mb_height) for next frame */
void rlxd_set_delta_qp( rlxd_t *r, const float *delta_qp )
{
    int n = r->mb_width * r->mb_height;
    memcpy( r->delta_qp, delta_qp, n * sizeof(float) );
}

/* enable/disable the per-MB QP hook. active=0 -> vanilla x264 (native
 * AQ/MB-tree offsets preserved), the correct baseline for RD evaluation. */
void rlxd_set_hook_active( rlxd_t *r, int active )
{
    r->hook_active = active ? 1 : 0;
}

void rlxd_close( rlxd_t *r )
{
    if( !r ) return;
    if( g_rlxd == r )
        g_rlxd = NULL;
    x264_encoder_close( r->enc );
    free( r->stats.energy );
    free( r->stats.intra_cost );
    free( r->stats.propagate_cost );
    free( r->stats.inv_qscale );
    free( r->stats.qp_map );
    free( r->delta_qp );
    free( r->recon );
    free( r );
}

/* copy last reconstructed frame (I420) into dst; returns 1 if available */
int rlxd_get_recon( rlxd_t *r, uint8_t *dst )
{
    if( !r || !r->recon_ready )
        return 0;
    memcpy( dst, r->recon, r->width * r->height * 3 / 2 );
    r->recon_ready = 0;
    return 1;
}

int rlxd_mb_width( rlxd_t *r )  { return r->mb_width; }
int rlxd_mb_height( rlxd_t *r ) { return r->mb_height; }


/* Registered only for the causal Gym bridge. Returning 0 cancels the pump. */
void rlxd_set_decision_callback(rlxd_t *r,
    int (*callback)(void *, const rlxd_stats_t *), void *context)
{
    r->decision_callback = callback; r->decision_context = context;
    r->decision_failed = 0;
}

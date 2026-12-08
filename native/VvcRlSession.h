#pragma once
// Online picture handshake. Inactive unless VVCRL_SESSION_DIR is explicitly set.
// The existing QG/lambda path stays in QpaProbe.h; this adds observation/outcome IO.
// Supports both legacy CTU128 (12 deltas in [-2, 2]) and QG64 (40 deltas in [-4, 6])
// selected explicitly via VVCRL_ACTION_GRID={ctu128|qg64}.
#include <atomic>
#include <chrono>
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <map>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>
#include "../../../thirdparty/nlohmann_json/single_include/nlohmann/json.hpp"

namespace vvenc { namespace VvcRl {
using Json=nlohmann::json;
inline const char* env(const char* k){const char* s=std::getenv(k);return s?s:"";}
inline bool enabled(){return *env("VVCRL_SESSION_DIR")!=0;}
struct Session {
  std::mutex mutex;
  std::map<int,std::vector<double>> activity;
  std::vector<int> actions;
  std::vector<int> part_modes;
  std::atomic<bool> any_part{false};
  std::chrono::steady_clock::time_point encode_start{};
  int seq=0,poc=-1,width=0,height=0,ctu=0;
  int action_grid=128,min_delta=-2,max_delta=2;
  uint64_t bits=0;
  bool pending=false;
};
inline Session& state(){static Session s;return s;}
inline bool has_part(){return state().any_part.load(std::memory_order_acquire);}
inline std::string path(const std::string& n){return std::string(env("VVCRL_SESSION_DIR"))+"/"+n;}
inline void atomic(const std::string& name,const Json& j){
  const std::string p=path(name),tmp=p+".tmp";
  {std::ofstream f(tmp,std::ios::binary);if(!f)throw std::runtime_error("Cannot create RL message");f<<j.dump();f.flush();if(!f)throw std::runtime_error("RL message write failed");}
  if(std::rename(tmp.c_str(),p.c_str())!=0)throw std::runtime_error("Cannot publish RL message");
}
inline void activity(int poc,int index,double value){
  if(!enabled())return;
  auto& s=state();std::lock_guard<std::mutex> lock(s.mutex);
  auto& a=s.activity[poc];if(index<0)throw std::runtime_error("Invalid RL CTU index");
  if(a.size()<=size_t(index)){a.resize(index+1,-1.0);}
  a[index]=value;
}
template<class SliceT,class CfgT> inline void before(const SliceT& slice,const CfgT& cfg){
  if(!enabled() || slice.pic->isPreAnalysis)return;
  auto& s=state();std::lock_guard<std::mutex> lock(s.mutex);
  if(s.pending)throw std::runtime_error("RL observed next picture before previous AU/RC outcome");
  s.width=cfg.m_SourceWidth;s.height=cfg.m_SourceHeight;s.ctu=int(slice.pic->cs->pcv->maxCUSize);
  if(s.width!=480 || s.height!=320 || s.ctu!=128 || cfg.m_maxParallelFrames!=0)
    throw std::runtime_error("RL v1 requires 480x320 CTU128 and serial pictures");
  const std::string grid_mode=env("VVCRL_ACTION_GRID");
  if(grid_mode.empty() || grid_mode=="ctu128"){s.action_grid=128;s.min_delta=-2;s.max_delta=2;}
  else if(grid_mode=="qg64"){s.action_grid=64;s.min_delta=-4;s.max_delta=6;}
  else throw std::runtime_error("Unknown VVCRL_ACTION_GRID: "+grid_mode);
  const int n_ctu=((s.width+s.ctu-1)/s.ctu)*((s.height+s.ctu-1)/s.ctu);
  const int n_act=((s.width+s.action_grid-1)/s.action_grid)*((s.height+s.action_grid-1)/s.action_grid);
  auto it=s.activity.find(slice.poc);
  if(it==s.activity.end() || it->second.size()!=size_t(n_ctu))throw std::runtime_error("Missing live QPA activity snapshot");
  std::vector<int> qp(n_ctu);for(int i=0;i<n_ctu;++i){qp[i]=slice.pic->ctuAdaptedQP[i];if(!std::isfinite(it->second[i]) || it->second[i]<0)throw std::runtime_error("Invalid activity");}
  s.poc=slice.poc;s.pending=true;
  Json j={{"schema","vvc-rl-online/1"},{"episode",env("VVCRL_EPISODE")},{"k",s.seq},{"poc",s.poc},
    {"width",s.width},{"height",s.height},{"ctu",s.ctu},{"action_grid",s.action_grid},{"bits_before",s.bits},
    {"qp",qp},{"activity",it->second},{"slice_qp",slice.sliceQp},{"temporal_layer",slice.TLayer},
    {"reference",bool(slice.pic->isReferenced)},{"slice_type",int(slice.sliceType)}};
  atomic("obs_"+std::to_string(s.seq)+".json",j);
  const auto deadline=std::chrono::steady_clock::now()+std::chrono::seconds(300);
  const std::string action=path("action_"+std::to_string(s.seq)+".json");
  Json a;
  while(true){
    std::ifstream f(action,std::ios::binary);
    if(f){f>>a;break;}
    if(std::chrono::steady_clock::now()>deadline)throw std::runtime_error("Timed out waiting for RL action");
    std::this_thread::sleep_for(std::chrono::microseconds(200));
  }
  if(a.at("episode").get<std::string>()!=env("VVCRL_EPISODE") || a.at("k").get<int>()!=s.seq || a.at("poc").get<int>()!=s.poc)
    throw std::runtime_error("RL action identity mismatch");
  s.actions=a.at("deltas").get<std::vector<int>>();
  if(s.actions.size()!=size_t(n_act))throw std::runtime_error("RL action shape mismatch");
  for(int d:s.actions)if(d < s.min_delta || d > s.max_delta)throw std::runtime_error("RL delta outside integer bins");
  s.part_modes.assign(size_t(n_act),0);
  bool has_nonzero_part=false;
  if(a.contains("part_modes")){
    s.part_modes=a.at("part_modes").get<std::vector<int>>();
    if(s.part_modes.size()!=size_t(n_act))throw std::runtime_error("RL part_modes shape mismatch");
    for(int m:s.part_modes){
      if(m < -2 || m > 3)throw std::runtime_error("RL part_mode outside [-2, 3]");
      if(m!=0)has_nonzero_part=true;
    }
  }
  s.any_part.store(has_nonzero_part,std::memory_order_release);
  s.encode_start=std::chrono::steady_clock::now();
}
inline int part_mode(int poc,int x,int y,int w,int h){
  auto& s=state();
  if(!s.any_part.load(std::memory_order_acquire))return 0;
  if(!s.pending || poc!=s.poc || x<0 || y<0 || w<=0 || h<=0 || x>=s.width || y>=s.height)return 0;
  const int g=s.action_grid;
  const int nx=(s.width+g-1)/g;
  const int right=std::min(s.width,x+w),bottom=std::min(s.height,y+h);
  // Conservative min-aggregation: any overlap with ROI (<0) or Guard Band (0)
  // NEVER gets pruned (>0). Only pure-BG CUs return >0.
  int best=3;
  bool found=false;
  for(int cy=y/g;cy<=(bottom-1)/g;++cy)for(int cx=x/g;cx<=(right-1)/g;++cx){
    const size_t idx=size_t(cy*nx+cx);
    if(idx<s.part_modes.size()){best=std::min(best,s.part_modes[idx]);found=true;}
  }
  return found?best:0;
}
inline int delta(int poc,int x,int y,int w,int h){
  auto& s=state();std::lock_guard<std::mutex> lock(s.mutex);
  if(!s.pending || poc!=s.poc || x<0 || y<0 || w<=0 || h<=0 || x>=s.width || y>=s.height)
    throw std::runtime_error("RL action used outside pending picture");
  const int g=s.action_grid;
  const int nx=(s.width+g-1)/g;
  const int right=std::min(s.width,x+w),bottom=std::min(s.height,y+h);
  double sum=0,area=0;
  for(int cy=y/g;cy<=(bottom-1)/g;++cy)for(int cx=x/g;cx<=(right-1)/g;++cx){
    const int a=(std::min(right,(cx+1)*g)-std::max(x,cx*g))*(std::min(bottom,(cy+1)*g)-std::max(y,cy*g));
    sum+=a*s.actions[cy*nx+cx];area+=a;
  }
  if(area<=0){throw std::runtime_error("Empty RL QG intersection");}
  return int(std::round(sum/area));
}
template<class PicT,class AuT> inline void after(const PicT& pic,const AuT& au){
  if(!enabled() || pic.isPreAnalysis)return;
  auto& s=state();std::lock_guard<std::mutex> lock(s.mutex);
  if(!s.pending || s.poc!=pic.poc || au.poc!=pic.poc)throw std::runtime_error("RL AU outcome identity mismatch");
  // Match VVEncImpl's Annex-B start-code accounting, including all SEI/headers.
  uint64_t bytes=0;bool first=true;
  for(const auto* unit:au){
    const auto t=unit->m_nalUnitType;
    const bool longCode=first || t==VVENC_NAL_UNIT_DCI || t==VVENC_NAL_UNIT_SPS || t==VVENC_NAL_UNIT_VPS || t==VVENC_NAL_UNIT_PPS || t==VVENC_NAL_UNIT_PREFIX_APS || t==VVENC_NAL_UNIT_SUFFIX_APS;
    bytes+=(longCode?4:3)+unit->m_nalUnitData.str().size();first=false;
  }
  if(!bytes){throw std::runtime_error("Empty RL AU");}
  const double encode_ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-s.encode_start).count();
  s.bits+=bytes*8;
  atomic("out_"+std::to_string(s.seq)+".json",{{"schema","vvc-rl-online/1"},{"episode",env("VVCRL_EPISODE")},
    {"k",s.seq},{"poc",s.poc},{"bits",bytes*8},{"bits_total",s.bits},{"encode_ms",encode_ms}});
  s.any_part.store(false,std::memory_order_release);
  s.activity.erase(s.poc);s.actions.clear();s.part_modes.clear();s.pending=false;++s.seq;
}
} }

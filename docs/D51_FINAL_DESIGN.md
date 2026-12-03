# D5.1 — thiết kế để phê duyệt, chưa triển khai

Phương án duy nhất được ưu tiên: **QPA control-variate + residual LOO; conditional proposal loại đúng baseline label; một bước gradient precondition bằng diagonal Fisher có floor theo batch, line search surrogate/KL thực**. Giữ mixture50/50, policy33 tham số,15 feature,H8,bốn option,native/D4/reward/cap và split16/4/30. Không thay prior khởi tạo0,40/0,20/0,20/0,20; không ép argmax khác O0.

Đây là thiết kế và phép tính offline trên artifact D5 đã có. Không chỉnh tracked source, commit/push, native encode, training candidate hoặc sử dụng Test30. Những proposal optimizer trong báo cáo là hướng một bước tính trong bộ nhớ tại từng incumbent D5 cũ; không phải một run D5.1 nối tiếp hay kết quả RD mới.

**1. Objective và phạm vi ký hiệu**

B=4 clip/update, T=32 option/clip, m=2 context lấy đều không hoàn lại. H=8 pictures theo coding order. θ_k là incumbent cố định trong cả batch; mỗi clip dùng nguồn random độc lập. Prefix h_it gồm state nhân quả và lịch sử đã có. Sau intervention, tiếp tục π_k trên state thực từng nhánh với common suffix uniforms U. GT chỉ thuộc reward/evaluator, không đi vào Actor.

Giữ nguyên `G_i=Σ picture_reward.train = 100[AP_i−AP_QPA,i−λ_r max(0,(B_i−C_i)/B_target,i)]`, với `C_i=1,02 min(B_target,i,B_QPA,i)`. Frozen price theo rate không cập nhật. J(θ)=E[G] vẫn là objective stochastic thu thập; deterministic argmax vẫn phải đo bằng bitrate–mAP thật. Đặt S là surrogate cần maximize, loss để minimize là −S. Không nhân thêm100, chia thêm32, whiten advantage hoặc cộng penalty lần nữa.

**2. Baseline/control-variate theo clip**

Từ QPA cùng clip/rate/protocol/runtime, tính `c_i=G_i^QPA=100 clip_objective(AP_QPA,i,AP_QPA,i,B_QPA,i,B_QPA,i,B_target,i,λ_r).raw`. Tương đương `−100λ_r max(0,(B_QPA,i−C_i)/B_target,i)`. Implementation phải gọi hàm objective hiện có thay vì tạo một công thức reward độc lập.

Đặt `R_i=G_i−c_i`; `b_i=c_i+(1/(B−1))Σ_{j≠i}R_j`; `A_i=G_i−b_i=R_i−mean_{j≠i}R_j`. Giữ c,b và old probabilities stop-gradient. Surrogate:

```text
S_on(θ) = (1/B) Σ_i Σ_t [π_θ(A_it|s_it)/π_k(A_it|s_it)] A_i
```

Tính hợp lệ: với Z_i=Σ_t ∇logπ_k(A_it|h_it), điều kiện theo clip identity,θ_k và dữ liệu các clip khác, b_i độc lập với mọi action của clip i. Do E[∇logπ_k(A|h)|h]=Σ_a∇π_k(a|h)=0, E[b_i Z_i]=0. Vì vậy E[ĝ_on]=∇J tại θ_k. Sự khác biệt so với LOO cũ là `(1/B)Σ_i Z_i[−c_i+mean_{j≠i}c_j]`, một control-variate có expectation0. Price/cap/QPA dùng để tính c_i phải cố định trong batch; không fit hệ số c từ return của chính clip i. Full-QPA outcome là baseline training, không phải thông tin hợp lệ để thêm vào policy input.

Không đổi G thành reward mới: archive tiếp tục lưu G nguyên bản; c,b,A là learner diagnostics riêng. E[raw gradient] được bảo toàn, không có nghĩa expected preconditioned/line-searched parameter displacement bằng gradient cũ hoặc J thật chắc chắn tăng.

| Update D5 cũ | ||g_on cũ|| | ||g_on CV|| | Cosine cũ/CV | Trace covariance bootstrap CV/cũ |
|---:|---:|---:|---:|---:|
| 1 | 9.1709 | 11.0201 | +0.9857 | 1.5231 |
| 2 | 1.8433 | 1.8433 | +1.0000 | 1.0000 |
| 3 | 21.9658 | 3.5633 | -0.9444 | 0.0350 |
| 4 | 0.8219 | 0.8219 | +1.0000 | 1.0000 |

Bootstrap giữ nguyên clip cluster,256 tổ hợp resample B=4 và tính lại LOO. Đây là empirical four-clip diagnostic, không phải variance dân số. Update3 trace giảm khoảng96,5%; update1 tăng52,3%; update2/4 không đổi vì c_i=0. Do đó chọn CV để loại phần biến thiên QPA objective đã biết, **không tuyên bố giảm phương sai ở mọi batch**. Không thêm critic hay chọn hệ số tối ưu từ chỉ bốn batch. Việc này vẫn không tạo ra state-dependent advantage nếu dữ liệu contrast không đủ.

**3. Proposal loại baseline label và paired estimator hợp lệ**

Sau khi có baseline action A tại context s: `q_0(a|s)=0,5π_k(a|s)+0,125`. Đặt `z_A=1−q_0(A|s)` và

```text
q_−(a|s,A) = 0                          nếu a=A
             q_0(a|s)/z_A              nếu a≠A

a_alt ~ q_− bằng một uniform riêng đã khóa
Δ_it = G_it(a_alt; U) − G_i

S_pair(θ) = T/(B*m) Σ_i Σ_{t∈S_i}
              [π_θ(a_alt|s_it)/q_−(a_alt|s_it,A_it)] Δ_it
S(θ) = 0,5 S_on(θ) + 0,5 S_pair(θ)
```

Không rejection-resample bằng q cũ. Đây là distribution conditional mới với denominator mới, support ba label còn lại và đúng một lần draw. Policy π vẫn có bốn option, không bị loại baseline khi triển khai. Giữ context inclusion m/T nên vẫn T/m=16, kể cả alias,zero,negative hoặc branch vượt cap.
Sampler triển khai phải draw trên danh sách đúng ba supported labels, gồm kiểm tra uniform ở0 và sát1; không tái dùng categorical D5 đang đòi cả bốn xác suất dương hoặc clamp kết quả thành label3 vì label3 có thể chính là baseline. Định nghĩa zero support là chính xác, không thay bằng epsilon rồi quên hiệu chỉnh denominator.

Chứng minh quan trọng: cố định prefix, baseline A và common random suffix U. G(a,U) là full outcome nếu buộc option a rồi tiếp tục π_k trên state riêng. Khi a=A, chính baseline được dùng nên G(A,U)−G(A,U)=0. Bởi vậy

```text
E_{a~q_−}[ ∇π_θ(a|s)/q_−(a|s,A) (G(a,U)−G(A,U)) ]
 = Σ_{a≠A} ∇π_θ(a|s)(G(a,U)−G(A,U))
 = Σ_a ∇π_θ(a|s)G(a,U) − G(A,U)Σ_a∇π_θ(a|s)
 = Σ_a ∇π_θ(a|s)G(a,U).
```

Thiếu support ở A không tạo bias vì term bị bỏ bằng0 chính xác, không phải vì π(A)=0. Lấy expectation suffix, context và base trajectory cho gradient contribution của policy-gradient tại θ_k. Nếu suffix không tiếp tục đúng π_k trên state thực hoặc xử lý zero term bằng reward đoán, chứng minh không còn áp dụng. Ở θ khác θ_k đây vẫn là local surrogate, không identity với J(θ) toàn rollout.

Hiệu quả sampling có một bảo đảm mạnh hơn CV: gọi X là contribution gradient dưới q_0, X(A)=0; dưới q_−, X_−(a)=z_A X(a). Với prefix/base/common-random potentials cố định, hai conditional means bằng nhau và `E[X_−X_−ᵀ]=z_A E[XXᵀ]`. Vì thế conditional covariance giảm theo PSD: `Cov(X)−Cov(X_−)=q_0(A)E[XXᵀ] ⪰0`. Không giả định các context cùng clip độc lập. Với independent proposal draws khi đã điều kiện theo batch/context/tape, law of total variance bảo toàn lợi ích loại self-draw; nó không bảo đảm CV+optimizer sẽ cải thiện RD.

Trên32 context cũ, z_A nằm0,4820–0,7941. Plug-in estimates của second-moment ratio mới/cũ theo batch là0,7746/0,6417/0,5583/0,6972. Đây là ước lượng từ sample cũ, không phải outcome mới đã quan sát; không dùng các ratio này làm cam kết variance tổng hoặc RD gain.

**4. Alias O0/O1: kiểm chứng hành động, không gộp option theo tên**

Không loại O1 khỏi q_− khi A=O0, không gộp logits/probability mass và không giả định90,17% alias ở D5 sẽ lặp lại trong D5.1. O0 là D4 thay đổi theo full observation mỗi picture; O1 cố định residual nên map bằng nhau tại picture đầu chưa đủ cho H8. ROI rỗng còn có thể làm O1/O2 alias; cùng một quy tắc exact-sequence xử lý được trường hợp này.

Chỉ sau khi đã draw a_alt, một checker offline có thể chứng nhận alias nếu: cùng prefix/physical/toolchain/teacher/π_k/tape; trên cả8 picture, alternative requested map đúng bằng baseline map; với O0 phải chạy frozen D4 trên full D4 observation hợp lệ, không reconstruct từ15 feature. Kiểm tra tuần tự: khi các map trước còn khớp thì encoder state/feedback trùng nên baseline observation hợp lệ cho bước kế; gặp một mismatch thì dừng chứng nhận và thực hiện native branch đầy đủ.

Nếu chứng nhận cả8 map bằng nhau, tại option boundary sau đó encoder state, StateBuilder, budget và previous requested maps bằng nhau. Contract policy không dùng previous option label/hidden option memory nên cùng π_k và future uniforms cho cùng suffix; toàn stream, AP và G bằng baseline. Được reuse baseline outcome với **alias certificate riêng**, Δ=0, q_− không đổi và không draw lại. Không giả record một native episode đã encode. Nếu không có đủ observation/source để chứng nhận hoặc không bảo đảm determinism của codec, phải encode; cùng AP/bit cuối một cách tình cờ không phải alias certificate.

Đọc baseline sequence sau khi trajectory đã thu là shortcut tính counterfactual trong learner, không cấp future information cho Actor hay dùng outcome để chọn proposal. Tất cả zero/negative/cap-exceeding contrasts vẫn ở batch. Không lấy số contrast nonzero thay cho m trong normalization.

**5. Optimizer được chọn: stateless diagonal-Fisher ascent, một bước chấp nhận/batch**

Tại θ_k, g=∇S(θ_k). Dùng tất cả128 state nền, full four-option policy distribution chứ không chỉ sampled action. Với D(s)=∂logits/∂θ,

```text
F = (1/(B*T)) Σ_s D(s)ᵀ [diag(π_k(s)) − π_k(s)π_k(s)ᵀ] D(s)
τ = 0,1 × max(trace(F)/33, 10^−12)
P_jj = 1/max(F_jj, τ)
d = P g
δ = sqrt(2κ/(dᵀF d)) d,     κ=0,05
```

F chỉ là curvature của policy33 tham số; không critic,Q-network,feature extractor hay additional trainable parameter. Floor ngăn chia cho curvature gần0, condition number của diagonal metric không quá khoảng330 khi trace hữu hạn. Nó là search metric, không L2 penalty trong S. Không first moment, EMA second moment hoặc optimizer state mang sang batch tiếp theo. Một proposal được commit là kết thúc update; không lặp20 gradient steps trên cùng batch.

Với g≠0 và P≻0, `gᵀd=Σ_j g_j²/max(F_jj,τ)>0`. Giả thiết finite được kiểm tra trước. Nếu do numerical roundoff một direction hữu hạn không ascent, fallback d=g rồi tính lại scalar KL scale và ghi rõ fallback. Nonfinite g/F hoặc data/schema mismatch là lỗi phải dừng, không fallback che giấu. Nếu g=0 thì không update. Nếu quadratic KL bằng0/không đáng tin dù g khác0, dừng proposal với diagnostic, không sinh bước vô hạn.

F chỉ cho predicted KL. Actual acceptance dùng forward mean KL trên toàn bộ128 state nền và Armijo:

```text
α ∈ {1, 1/2, ..., 2^−20}
K = mean_s KL(π_k(.|s) || π_{θ_k+αδ}(.|s))
accept iff finite AND K≤0,05 AND
 S(θ_k+αδ) − S(θ_k) ≥ 10^−4 α gᵀδ
```

Không fraction nào đạt thì giữ θ_k; không cập nhật moment/RNG collection một cách giả để tỏ ra đã học. Cách này loại hẳn bất nhất “θ đi fraction nhỏ nhưng Adam moments đi một bước đầy đủ”. Armijo bảo đảm ascent của sampled surrogate, không bảo đảm J thực hoặc deterministic RD tăng. Mean KL không phải bound cho mọi state Validation chưa thấy; rủi ro generalization vẫn còn.

**So sánh các lựa chọn, và vì sao không chọn phương án còn lại:**

- Fresh Adam theo batch sửa stale momentum. Bước đầu tương đương preconditioning g/(|g|+ε) và là ascent, nhưng nếu lặp nhiều inner steps vẫn có momentum đổi hướng và state/backtracking mismatch. Fresh Adam một bước là đối chứng hợp lệ, song preconditioner phụ thuộc reward-gradient sample thay vì geometry π; D5.1 chọn diagonal Fisher để tách geometry state/policy khỏi gradient magnitude.
- Gradient thuần d=g là ascent, không có moment issue; làm fallback. Nó bỏ qua chênh scale/curvature giữa15 feature và các bias, nên không chọn làm direction chính.
- Giữ Adam cũ và fallback khi gᵀd≤0 chỉ chữa lúc đã xảy ra đảo dấu; các direction còn dương nhưng gần vuông góc vẫn chịu momentum lịch sử. Với CV, direction carried-Adam đã non-ascent ngay update3 và4 của artifact cũ. Không giữ cơ chế đó làm chính.
- Full inverse Fisher có damping0,001 trace/33 được tính để kiểm tra rủi ro. Dù surrogate gain lớn, parameter displacement khoảng4,59–9,89 so với0,19–0,56 ở diagonal có floor. Với B=4 và ít contrast, không chọn phương án khai thác mạnh weakly identified directions chỉ vì in-sample surrogate cao hơn. Chưa có RD evidence cho full Fisher. Diagonal floor0,1 được khóa trước run mới, không tune theo Validation.

**6. Đối chiếu offline trên cả bốn update**

Mỗi phép thử bắt đầu độc lập từ θ_k D5 thực tế của batch đó. Đổi baseline sang CV, giữ các branch hiện có với denominator q_0 thực sự đã lấy mẫu, rồi tính một proposal optimizer; không nối chúng thành một run D5.1 giả. Tất cả optimizer hướng hợp lệ được scale cùng local Fisher KL radius trước line search để so sánh hướng, không so LR magnitude.

| Update | Directional cosine(g,d) | α nhận | KL thực | Δsampled surrogate | ||Δθ|| |
|---:|---:|---:|---:|---:|---:|
| 1 | 0.6875 | 1.00 | 0.043558 | +1.657888 | 0.5567 |
| 2 | 0.7112 | 0.50 | 0.013116 | +0.173573 | 0.1915 |
| 3 | 0.7364 | 1.00 | 0.042345 | +0.585379 | 0.4618 |
| 4 | 0.5339 | 1.00 | 0.045208 | +0.127443 | 0.3932 |

Cả bốn direction chọn đều ascent, nhận được bước thỏa Armijo/KL, không cần fallback. Điều đã xác nhận: thiết kế loại được nguyên nhân update4 bị bỏ do momentum và không cần ghi moments không tương ứng displacement. Điều chưa xác nhận: liệu direction này khai thác signal đúng, có vượt boundary hữu ích, hoặc có cải thiện actual bitrate–mAP.
Không che mâu thuẫn còn lại: paired surrogate của proposal chọn ở batch1 vẫn giảm0,00997; ở batch2/3/4 tăng0,13902/0,04207/0,10666. Acceptance tối ưu mixture đã khóa, không buộc từng estimator hữu hạn cùng tăng. Không được diễn giải cả bốn bước mixture ascent thành bốn bước cải thiện paired credit assignment hoặc content adaptation.

**Không relabel old proposal:** trong data cũ, B~q_0. Nếu dùng conditional target q_− thì cần outer importance ratio `q_−/q_0=1/z_A` khi B≠A. Nhân với contribution mới `π_θ(B)Δ/q_−(B)` cho đúng `π_θ(B)Δ/q_0(B)` cũ; self term bằng0. Chỉ lọc17 sample rồi dùng q_− với m=2 như thể đã thu theo distribution mới là sai. Ta tính được các probabilities/new planned labels cho32 context, nhưng nhiều outcome của new label chưa có; không bịa chúng.

Kiểm tra liệt kê toán học synthetic (không phải VVC experiment): gradient CV error tối đa 6.94e-17; mean/second-moment identity của conditional proposal error 3.12e-17; PSD difference chỉ có eigenvalue âm ở roundoff cỡ10⁻¹⁸. Đây hỗ trợ công thức, không thay thế kiểm chứng actual branch collection.

Tệp bằng chứng: `D51_OFFLINE_EVIDENCE.json`, `optimizer_direction_comparison_4_updates.csv`, `optimizer_line_search_trials.csv`, `conditional_proposal_32_contexts.csv`, `EQUATION_CHECKS.json`. Scripts tạm trong workspace `_build/d51_offline_design.py`, `_build/d51_equation_checks.py`; không có thay đổi source triển khai.

**7. Thuật toán thống nhất**

```text
initialize θ0 exactly as D5 (.40,.20,.20,.20); frozen D4/prices unchanged
freeze four-batch Train schedule, context indices, RNG domains and evaluation rule
for k = 0..3:
    freeze incumbent θk
    collect 4 independent base clips under πk (or exact-compatible first-batch import)
    for each clip i:
        Gi = original total train return; ci = original QPA objective *100
        draw m=2 uniform distinct context indices, independent of actions/outcomes
        for each t:
            A = base option at t
            q0 = .5*pi_k(s_it) + .125
            qminus = q0/(1-q0[A]); qminus[A] = 0
            a = one categorical draw on the three supported labels
            if exact sequence alias certificate is available:
                Galt = Gi; keep Δ=0 and the sampled qminus
            else if exact cached potential outcome matches this already-fixed draw:
                import Galt with donor provenance and current AP/runtime checks
            else:
                replay exact prefix; force a for H=8
                continue pi_k on branch causal state using common suffix uniforms
                retain full Galt, including negative/over-cap results
            append branch record (A,a,qminus,Gi,Galt,continuation,proof)
    Ai = (Gi-ci) - mean_{j!=i}(Gj-cj)
    form S=.5*S_on_CV + .5*S_pair_conditional
    compute g,F at θk on all 128 base states
    if g==0: θnew=θk
    else: diagonal-Fisher ascent direction + actual Armijo/KL line search
    persist θnew, RNG/collection phase, source/method/data bindings and diagnostics
    # No persistent Adam state. Next batch is collected under θnew.
after all 16 Train clips:
    deterministic Val grid for checkpoints 1,2,3,4
    select best cap-feasible pooled BD-rate AP50:95 vs QPA;
    tie by BD-mAP then earlier checkpoint; freeze selected checkpoint
    only if candidate adds value vs D4/fixed: compare remaining unconditional controls
    do not run Test30 in this phase
```

Giữ một gradient update được chấp nhận/batch là có chủ đích: dùng trust-region budget cho direction tại incumbent, tránh fit lại nhiều lần sampled surrogate và lặp accumulation trên data cũ. Không khẳng định đây là optimum của surrogate; nếu chưa đủ học, phải đánh giá bằng candidate outcome chứ không lén tăng inner steps. Không entropy/diversity/L2/critic/Q-network mới.

**8. Cache và ngân sách encode cụ thể**

Giữ cùng lịch16 video/rate,seed20261202,4×4 clip,m=2,T=32. Run mới khởi tạo θ0 chứ không warm-start checkpoint D5 best/final hoặc khôi phục Adam. Tất cả QPA16 Train, QPA20 Val,D4 best30 Val20 đã có trong cache;9 fixed Val trước đây thiếu đã có trong SAFE. Hai nhóm này cho đủ76 reference roles, với alias ở những stream thực sự tương đương. Tái dùng phải có physical/GT/detector/native/prices/source-pixel proof; đổi metric runtime thì re-decode/re-score, không encode lại.

Batch1 có thể import4 base D5 vì π0,feature/native/continuation/tape và initial state giống hệt. Đã tính lại8 draw conditional bằng uniforms khóa:3 alt có đúng native outcome cache,2 alt O1 có exact static-map alias certificate với baseline trên cảH8,3 alt chưa có outcome. Do đó batch1 cần tối đa3 encode mới sau compatibility check. Không đổi draw để tận dụng cache. Từ batch2 policy thay đổi nên **không** coi trajectory update2–4 D5 là dữ liệu on-policy D5.1.

| Giai đoạn | Có import cache chứng minh được | Dự phòng không import batch1 |
|---|---:|---:|
| Train batch1 | 3 | 12 |
| Train batch2–4 | ≤36 | ≤36 |
| Tổng Train | ≤39 | ≤48 |
| Val bốn checkpoint ×20 | ≤80 | ≤80 |
| Đến chọn best | **≤119** | **≤128** |
| Hai unconditional chưa có: O2 và O3, nếu candidate đủ điều kiện | ≤40 | ≤40 |
| Đến đối chứng đủ cả bốn constant options | **≤159** | **≤168** |

O0 unconditional đã là frozen D4; O1 là fixed control, nên không encode lại hai option đó. Tôi đề xuất kiểm tra cảO2 vàO3 trong giai đoạn đối chứng có điều kiện thay vì chọn một option hằng bằng surrogate nhiễu rồi gọi đó là đối chứng mạnh nhất. Đây chỉ là hai control còn thiếu của action space bốn option, không một dãy ablation phương pháp. Nếu candidate không cải thiện D4/fixed thì dừng trước40 encode này. Test30 không nằm trong ngân sách và chưa được dùng/chạy. Encoder attempts hỏng vẫn tính vào ceiling; không vượt ceiling để retry ngầm.

Các con số119/159 phụ thuộc compatibility import;128/168 là upper bound không lấy savings batch1 nhưng vẫn dùng reference cache đã chứng minh. Nếu reference compatibility trên host không đạt, phải công khai inventory thiếu và chốt lại ceiling trước chạy, không giả định cache tồn tại. Alias ở các batch mới hoặc candidate all-O0 có thể giảm thực tế thêm; không tính trước savings chưa có bằng chứng.

**9. Phạm vi source sẽ sửa nếu được phê duyệt**

- `vvcrl/d51.py` mới: contract riêng, c_i/residual-LOO, masked proposal/importance, estimator, diagonal-Fisher step và checkpoint method metadata. Tái dùng OptionPolicy/features/D4 loader; không đổi lớp policy D5 gốc.
- `vvcrl/d51_run.py` mới: orchestration4 batch, planned conditional draws, donor import manifest, snapshot/selection/budget. Dùng chung utilities native/context/reference/RD hiện có; điểm nối nhỏ trong `d5_run.py` để nhận explicit method contract nếu cần, giữ default D5 nguyên hành vi.
- `vvcrl/d5_episode.py`: điểm nối nhận contract/schema rõ ràng với default D5 cũ; checker exact-alias ở helper D5.1, full D4 observation và provenance riêng. Không sửa NativeProcess,VVenC,StateBuilder,reward/metrics. Alias record là reference+certificate, không fake native episode hay PPO value/log-prob.
- `scripts/make_d51_notebook.py`, bundler/verifier: notebook và source pin D5.1 mới, dùng read-only Kaggle inputs như IOFix. Không overwrite source bundle D5 đang có. Bundle manifest/runtime verifier nhận expected D5.1 contract tường minh; không thay nhãn sampling của source D5 cũ.
- `tests/test_d51.py` và tài liệu/manifest: baseline/proposal exact-gradient enumeration, alias sequence equivalence and rejection, q denominators, one-step ascent/Armijo/KL, zero-gradient, old-contract rejection, exact-import legality, notebook/resume. Không mở audit toàn repo hoặc lặp native smoke không bị ảnh hưởng.

Checkpoint D5.1 lưu weights,RNG,collection/update phase,contract/baseline/proposal/optimizer settings, frozen D4+prices,source/native/data/detector/GT identities và donor provenance. Không cần Adam moments; F/preconditioner phải được recompute từ batch đúng binding hoặc lưu đủ dữ liệu để recompute. Branch schema phải phân biệt native/certified-alias/exact-donor và q_0,q_−,baseline label,normalizer. Resume D5 cũ thành D5.1 phải bị từ chối; exact donor import là luồng riêng, không silent resume.

**10. Tiêu chí đánh giá và điều kiện dừng**

Cấp implementation: estimator giữ đúng expectation, kiểm tra zero omitted term và alias sequence, toàn bộ invalid/negative outcomes được giữ, raw reward accounting không đổi, gᵀd>0 khi g≠0, actual KL≤0,05 và Armijo đạt, không hidden optimizer history. Các điều này chỉ chứng minh cơ chế, không chứng minh nghiên cứu thành công.

Cấp outcome: báo đủactual bitrate,AP50,AP50:95,caps,pooled BD-rate/BD-mAP,cả hai integration domains cho cả4 checkpoint và các reference; giữ báo cáo trường hợp overlap undefined và baseline vượt cap. Chọnbest như D5:20/20 cap và metric hữu hạn, minQPA BD-rate AP50:95, tie maxBD-mAP rồi checkpoint sớm. Không chọn theo gradient hoặc surrogate.

Để tiếp tục nghiên cứu hiệu quả mới: best phải có cải thiện incremental thực so với frozen D4 và fixed, không chỉ soQPA; báo cảBD-rate âm vàBD-mAP dương theoAP50:95 cùngcap. Nếu chỉsurrogate tăng hoặcprobabilities đổi màdeterministic policy bằngD4, chưa đạt và không dùngTest30 để dò lợi ích. Nếuaction đổi nhưngRD không vượtcontrol, cũng chưa đạt. Không đặt ngưỡng−10% mới tùy tiện; cỡ effect và giới hạn bốn video Validation phải được báo minh bạch.

Chỉ được nói content-adaptive RL bổ sung giá trị vượt các option hằng khi so sánh được O0/O1/O2/O3 đầy đủ trong cùng protocol và D5.1 vượt đối chứng mạnh tương ứng; action diversity không phải tiêu chí. Với chỉ16 Train/4 Val và một seed, ngay cả kết quả dương vẫn chưa là kết luận generalization Test30.

Ba giả thuyết chưa được chứng minh: CV giảm variance ngoài các clip cóQPA penalty lớn; conditional proposal tạo đủcontrast nội dung phân biệt hơn alias; estimator mới+optimizer ascent biến thànhdeterministic RD gain. Trong ba việc này, chỉloại stale momentum và bỏ self-proposal không đổi expectation có bảo đảm cơ chế/toán học. Không tuyên bố D5.1 đã thành công trước phép đo policy hoàn chỉnh.


# Mathematical specification of the single proposal

## 1. Joint anchored objective

For each sample, channel group of width p, and integer shift d, take equally spaced point samples only on the valid overlap. Center them to R_d, I_d. Set n=max(1, number of points−1), C_R=R_d^T R_d/n, C_I=I_d^T I_d/n, C_RI=R_d^T I_d/n. Define ridge metrics B_R=C_R+eps I, B_I=C_I+eps I and M_d=B_R^(-1/2) C_RI B_I^(-1/2). The whitened factors have operator norms ≤1 after division by sqrt(n), so ||M_d||_2≤1. This holds even with rank-deficient covariances.

For gamma=1+anchor_margin>1, solve over finite shifts and independent group orthogonal matrices:

    max_(d,Q_g ∈ O(p)) (1/Gp) sum_g [tr(Q_g^T M_{d,g}) − gamma/2 ||Q_g−I||_F²] − lambda||d||².

The score for each d is exactly

    s(d) = mean_g(||M_{d,g}+gamma I||_* / p − gamma) − lambda||d||².

Because ||Q−I||_F²=2p−2tr(Q), each Q*=polar(M+gamma I). A finite search returns the joint maximizer before the conservative acceptance rule. If the best score fails to exceed s(0) by the margin eta, choose d=0. This rejection rule is distinct from unconstrained joint optimality. Ridge covariance is estimated only on valid overlap, and the same selected statistics are used for the channel transformations.

## 2. Unique and stable relative rotation

Weyl's inequality yields sigma_min(M+gamma I)≥gamma−||M||_2≥gamma−1>0. Thus the orthogonal polar factor is unique. Classical polar perturbation inequality yields for two valid M,N:

    ||Q(M)−Q(N)||_F ≤ 2||M−N||_F/[sigma_min(M+gamma I)+sigma_min(N+gamma I)]
                      ≤ ||M−N||_F/(gamma−1).

At M=0, Q=I. The symmetric part of M+gamma I is positive definite, implying the orthogonal polar factor has eigenangles strictly within (−pi/2,pi/2). Hence H=polar(I+Q) is its unique principal orthogonal square root. H²=Q. With centered whitened samples X,Y, the symmetric rotations XH and YH^T satisfy <XH,YH^T>_F = n tr(Q^T M). Thus the midpoint rotations realize the same relative joint objective rather than applying the full rotation twice. The unanchored ablation may be nonunique; if I+Q is numerically singular it uses the one-sided pair (Q,I), which has the same relative rotation.

## 3. Quantitative covariance distortion

For either modality set A=B^(-1/2) H B^(1/2) (or use H^T for IR). Then A^T B A=B exactly in real arithmetic. If C is the unregularized sampled covariance, B=C+eps I, giving the exact identity:

    A^T C A−C = eps(I−A^T A).
    ||A^T C A−C||_F ≤ eps sqrt(p)(1+kappa_2(B)).

For a full-overlap covariance C_full, E=B−C_full includes ridge and point-sampling discrepancy. The general bound is

    ||A^T C_full A−C_full||_F ≤ (1+kappa_2(B))||E||_F.

These claims concern the canonical affine candidate about a sampled mean, not the final masked, learned, translated residual. Full-resolution means are not generally exactly preserved. Finite precision introduces small numerical errors.

## 4. Shift decision stability

The nuclear norm is Lipschitz: | ||M+gamma I||_*−||N+gamma I||_* |/p ≤ ||M−N||_F/sqrt(p). If all scores change by at most delta, a unique winner with margin >2delta remains the winner. The acceptance decision also remains stable if the clean gain over zero is separated from eta by >2delta. If the zero displacement is selected by rejection, a sufficient condition is max_d(s(d)−s(0)) < eta−2delta. The implementation exposes the score margin and acceptance gain; it does not claim unconditional recovery.

A measurable perturbation bound for each group: let centered sample errors be E_R,E_I. Then

    ||Delta C_R||_2 ≤ (2||R||_2||E_R||_2 + ||E_R||_2²)/n,
    ||Delta C_RI||_2 ≤ (||R||_2||E_I||_2 + ||E_R||_2||I||_2 + ||E_R||_2||E_I||_2)/n.

With ridge floor eps, inverse square roots obey ||B^(-1/2)−B'^(−1/2)||_2 ≤ ||B−B'||_2/(2 eps^(3/2)), by the resolvent integral. Telescoping M=W_R C_RI W_I and using ||W||_2≤eps^(−1/2) bounds ||Delta M||_2 by

    ||Delta C_RI||_2/eps
    + ||Delta C_R||_2 ||C_RI||_2/(2 eps²)
    + ||C'_RI||_2 ||Delta C_I||_2/(2 eps²),

using consistent left-to-right telescoping (the first covariance term uses C_RI and the second uses C'_RI). Since ||Delta M||_F≤sqrt(p)||Delta M||_2, the maximum group-averaged bound gives delta. This is conditional on fixed sample locations and overlap for each compared d. It is not yet a network-wide Lipschitz theorem; the discrete selection is discontinuous at ties/thresholds.

## 5. Learned residual with exact Euclidean trust-ball projection

Per-group c=mean(clip(singular_values(M),0,1)). Gate g=c sigmoid(k(c−tau)). If cross-covariance is zero, g=0 and the whole operator returns raw concatenation, even after training. On valid overlap only, train two grouped 1x1 residual maps of canonical candidate differences. Let Z=concat(R,I), D be the concatenated corrections, radius r=rho||Z||_F. Output

    F(Z)=Z+P_{||·||_F≤r}(D),
    P(D)=D if ||D||≤r; else rD/||D||.

Consequently ||F(Z)−Z||_F≤rho||Z||_F and (1−rho)||Z||_F≤||F(Z)||_F≤(1+rho)||Z||_F. Zero adapter initialization yields F(Z)=Z exactly. These are magnitude bounds, not a global input sensitivity theorem. Statistics and discrete search are detached in PyTorch, so gradients flow through selected live features and adapters, not through SVD/search.

## Scope

The joint anchored objective, shared overlap statistics, midpoint realization, zero-information gating and exact trust projection are implemented as a single operator. Classical Procrustes, polar perturbation, whitening and projection are not claimed as new mathematics. Stronger originality claims require literature comparison and empirical verification. Useful future result: a complete piecewise stability bound including learned adapter norms, sampled statistics, gate changes and the margin-controlled branch selection.

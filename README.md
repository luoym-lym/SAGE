# SAGE: Subpopulation-Aware Generative Enhancement for Mitigating Spurious Correlations

<p align="center">
  <img src="https://img.shields.io/badge/AAAI%202027-Accepted-blue" alt="AAAI 2027">
  <a href="https://arxiv.org/abs/2609.01051"><img src="https://img.shields.io/badge/arXiv-2609.01051-b31b1b.svg" alt="arXiv"></a>
  <img src="https://img.shields.io/badge/Code-Coming%20Soon-orange" alt="Code Coming Soon">
</p>

**Yiming Luo**<sup>1</sup>, **Rongqiang Zhao**<sup>1,2,*</sup>, **Jie Liu**<sup>1,2</sup>  
<sup>1</sup>Harbin Institute of Technology &nbsp;·&nbsp; <sup>2</sup>State Key Laboratory of Smart Farm Technologies and Systems  
<sub><sup>*</sup>Corresponding author</sub>

Official repository for **"SAGE: Subpopulation-Aware Generative Enhancement for Mitigating Spurious Correlations"** (*AAAI 2027*).

---

## 🚀 Code Release

> **Coming Soon:** We are currently cleaning up and organizing the official PyTorch implementation, training/evaluation scripts, and reproduction instructions. The full codebase will be released in this repository soon. Stay tuned!

---

## Abstract

Spurious correlations pose a significant challenge to the robustness of modern machine learning. The inherent imbalance in dataset distributions often leads traditional Empirical Risk Minimization (ERM) models to rely on majority spurious attributes for classification, resulting in poor performance on minority groups. This problem becomes particularly challenging when the spurious attributes are unavailable. Existing group-label-free methods often upsample minority groups or misclassified real training examples; repeating the same instances can reduce effective diversity and encourage overfitting. To mitigate these spurious correlations from a data-centric perspective in the absence of prior knowledge, we introduce **Subpopulation-Aware Generative Enhancement (SAGE)**, a two-stage generative augmentation framework. Using cluster-derived sub-labels and class labels, we adapt a conditional diffusion model via LoRA alongside learnable sub-label token embeddings, generating targeted synthetic data to fill underrepresented regions in the training set and construct a sub-label-balanced synthetic reweighting set for last-layer reweighting. We experimentally show that SAGE achieves 89.5%, 85.7%, and 79.1% worst-group accuracy on Waterbirds, CelebA, and MetaShift, respectively, outperforming the best group-label-free baselines by up to 7.7 percentage points.

---

## Citation

If you find our work useful in your research, please consider citing:

```bibtex
@inproceedings{luo2027sage,
  title     = {SAGE: Subpopulation-Aware Generative Enhancement for Mitigating Spurious Correlations},
  author    = {Luo, Yiming and Zhao, Rongqiang and Liu, Jie},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence (AAAI)},
  year      = {2027},
  url       = {https://arxiv.org/abs/2609.01051}
}
```

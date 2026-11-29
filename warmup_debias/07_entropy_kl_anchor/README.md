# 07_entropy_kl_anchor — 对照 C1：干净基座 $\theta_0$ 熵自适应 KL 锚定 SFT

轻量级信息论对照基线：利用冻结的干净基座 $\theta_0$ 计算每个 response token 的条件熵 $H_t$，在低熵位点保留正常 CE 学习知识，在高熵位点降低 CE 权重并增强向 $\theta_0$ 分布的 KL 锚定。不依赖任何 $n$-gram 窗口假设。

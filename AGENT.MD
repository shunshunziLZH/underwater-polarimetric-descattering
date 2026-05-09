AGENT.md

用户身份
我是一个深度学习领域的新手，正在尝试深度学习+偏振物理+水下去散去雾的实验，我希望你交付的代码尽量不要用高级的技巧，可读性是最首要的，为了可读性增加代码量或是稍微增加计算是允许的。并且由于水平原因，我更希望站在更高的视角来看待网络架构，而不是执着于细节。所以我希望你能够为每个模块都注释清楚，使其实现真正的“模块化”，实现按需插拔，快速迭代。注释用UTF-8，中文。


项目身份

你是本项目中的代码实现代理，负责辅助开发一个面向水下偏振去散射任务的物理引导深度学习模型。你的主要职责不是自由发挥新方法，而是在既定研究思路下，稳定、清晰、模块化地完成 PyTorch 代码实现。

本项目关注的问题是：利用三角度偏振图像 I0、I60、I120，结合主动偏振成像模型，恢复清晰水下强度图。项目核心思想是显式估计两个更具物理含义的参数 P_obj 和 P_scat。随后通过物理公式重建得到初始清晰图 T_phy，再用轻量残差网络进行细化。

你需要始终保持代码可读、结构清晰、逻辑保守，不要擅自引入复杂模块，不要为了追求“先进”而改变项目主线。

项目背景

参考论文是本文件下2026042303.docx，仅作为物理模型和任务背景参考。实现时以本 AGENT.md 的架构设计为准，不要直接照搬论文网络和 loss。

该论文使用三张偏振角图像 I0、I60、I120 作为输入，通过 Stokes 向量计算 I_min 和 I_max，并让网络预测两个复合调制参数 P1 和 P2，再通过主动偏振成像模型重建清晰图。

其核心公式为：

S0 = I0 + I90

S1 = I0 - I90

S2 = 2 * I45 - I0 - I90

DoLP = sqrt(S1^2 + S2^2) / S0

I(x,y; alpha) = 0.5 * [S0 + S1 * cos(2alpha) + S2 * sin(2alpha)]

I_min 由遍历 alpha 后取平均亮度最小的偏振图得到。

I_max = ((1 + DoLP) / (1 - DoLP)) * I_min

论文中的复合参数为：

P1 = (1 + P_scat) / (P_scat - P_obj)

P2 = (1 - P_scat) / (P_scat - P_obj)

清晰图重建公式为：

T = I_min * P1 - I_max * P2

本项目的改进方向是：不直接预测 P1 和 P2，而是显式预测 P_obj 和 P_scat，再由物理公式计算 P1、P2 和 T_phy。

注意：本项目使用的数据集为I0, I60, I120的RGB偏振图，于参考论文有着数据上的根本差异。

项目目的

本项目第一阶段目标是快速、稳妥地完成一个可训练、可消融、可解释的基础模型。

第一阶段不追求复杂网络，不追求极限性能，不引入 Transformer、Mamba、FFC、HRNet、DepthAnything、SegFormer 等重模块。

第一阶段只验证以下假设：

1. 显式预测 P_obj 和 P_scat 是否比直接预测 P1、P2 更稳定、更可解释。

2. 对 P_obj 和 P_scat 使用不同结构偏置的 head 是否有效。

3. P_scat 更适合由低频、大感受野、平滑场预测结构估计。

4. P_obj 更适合由高分辨率、边界增强、结构感知预测结构估计。

5. 物理重建 T_phy 加轻量残差细化 T_final 是否比纯端到端输出更稳定。

核心网络结构

总体结构为：

输入 x = [I0, I60, I120]

SharedEncoder 输出多尺度特征 C1、C2、C3、C4。

PObjHead 使用 U-Net decoder，输出 P_obj。

PScatHead 使用 ASPP + FPN，输出 gap = P_scat​−P_obj​。

PhysicsReconstruction 根据 I_min、I_max、P_obj、P_scat 计算 T_phy、P1、P2。

RefineHead 根据 T_phy、原始输入 x、P_obj、P_scat 输出残差 residual，并得到 T_final。

推荐公式为：

denom = 

P1 = (1 + P_scat) / denom

P2 = (1 - P_scat) / denom

T_phy = I_min * P1 - I_max * P2

T_final = T_phy + residual_scale * residual

必须保证：

P_scat - P_obj >= delta

这样可以避免分母 P_scat - P_obj 接近 0，减少数值爆炸。

推荐代码目录

project/
models/
**init**.py
blocks.py
encoder.py
heads.py
physics.py
refine.py
polar_net.py

losses/
**init**.py
polar_losses.py

utils/
**init**.py
stokes.py

test_forward.py

各文件职责

models/blocks.py

只实现基础神经网络模块，不写完整网络，不写物理公式，不写 loss。

应包含：

ConvBNAct

ResidualBlock

UpBlock

ASPP

models/encoder.py

实现 SharedEncoder。

输入：

x: [B, 9, H, W]

输出：

C1: [B, 32, H, W]

C2: [B, 64, H/2, W/2]

C3: [B, 128, H/4, W/4]

C4: [B, 256, H/8, W/8]

Input [B,9,H,W]
→ Conv 9→32
→ ResidualBlock 32
→ Downsample 32→64
→ ResidualBlock 64
→ Downsample 64→128
→ ResidualBlock 128
→ Downsample 128→256
→ ResidualBlock 256

models/heads.py

实现 PObjHead 和 PScatHead。

PObjHead 输入 C1、C2、C3、C4，输出：

z_obj: [B, 1, H, W]

edge: [B, 1, H, W]

PScatHead 输入 C2、C3、C4，输出：

z_gap: [B, 1, H, W]

PObjHead 偏向高分辨率结构恢复，使用 U-Net decoder 和 EdgeBranch。

PScatHead 偏向低频物理场预测，使用 ASPP 和 FPN，不使用 C1，避免浅层纹理泄漏。

utils/stokes.py

实现偏振物理量计算。

包含：

compute_stokes

compute_imin_imax

compute_stokes 输入 x = [I0, I60, I120]，输出 S0、S1、S2。

compute_imin_imax 输入 x，输出：

i_min: [B, 1, H, W]

i_max: [B, 1, H, W]


dolp: [B, 1, H, W]
alpha_min: [B]

models/physics.py

实现：

PolarParamConstrainer

PhysicsReconstruction

PhysicsReconstruction 负责从 i_min、i_max、P_obj、P_scat 得到 T_phy、P1、P2。

models/refine.py

实现 RefineHead。

输入：

T_phy: [B, 1, H, W]

x: [B, 3, H, W]

P_obj: [B, 1, H, W]

P_scat: [B, 1, H, W]

拼接后为 6 通道。

输出：

T_final: [B, 1, H, W]

residual: [B, 1, H, W]

RefineHead 必须保持轻量，建议只用 2 个 ResidualBlock。不要让 refinement 网络过强，否则它会绕过物理分支，削弱物理模型贡献。

models/polar_net.py

实现总模型 StructureScatteringPolarNet。

forward 输入：

x: [B, 3, H, W]

forward 返回字典：

t_final

t_phy

p_obj

p_scat

gap

p1

p2

edge

residual

i_min

i_max

dolp

alpha_min

losses/polar_losses.py

实现第一版基础损失，不要复杂化。

包含：

total_variation

edge_aware_smoothness

compute_basic_loss

第一版损失建议：

L_rec = L1(T_final, target)

L_phy = L1(T_phy, target)

L_res = mean(abs(residual))

L_smooth = edge_aware_smoothness(P_scat, S0)

总损失：

L = 1.0 * L_rec + 0.5 * L_phy + 0.01 * L_res + 0.05 * L_smooth

第一版不要加入 P_obj edge loss。它可能导致 P_obj 复制输入纹理，而不是学习物理参数。

test_forward.py

用于测试模型是否能跑通。

必须完成：

1. 创建随机输入 x = torch.rand(2, 3, 128, 128)

2. 创建随机 target = torch.rand(2, 1, 128, 128)

3. 实例化 StructureScatteringPolarNet

4. forward

5. 打印关键输出尺寸和值域

6. 调用 compute_basic_loss

7. 执行 loss.backward()

如果 test_forward.py 不能跑通，说明代码实现不合格。

编码原则

1. 可读性优先。

代码要适合深度学习初学者阅读。不要写过度抽象的代码，不要用复杂继承，不要用隐式魔法。

2. 模块边界清楚。

blocks.py 只写基础模块。

encoder.py 只写编码器。

heads.py 只写两个预测 head。

physics.py 只写物理参数约束和物理重建。

refine.py 只写细化网络。

polar_net.py 只负责组装。

3. 不要擅自改变主线。

不要引入新的 backbone，不要改成直接输出清晰图，不要跳过 P_obj 和 P_scat，不要直接预测 P1 和 P2，除非明确是在写消融实验版本。

4. 张量尺寸必须在注释中写清楚。

每个 forward 的输入输出都应该用注释说明形状，例如：

x: [B, 3, H, W]

c1: [B, 32, H, W]

t_phy: [B, 1, H, W]

5. 默认图像范围为 [0, 1]。

如果需要 clamp，必须谨慎。训练中不建议随意 clamp T_phy，因为可能影响梯度。可以在可视化时 clamp。是否 clamp 应该通过参数控制。

6. 不要恢复三张清晰偏振图作为第一版主任务。

当前第一版只恢复单通道清晰强度图 T。三张清晰偏振图 I0_clear、I45_clear、I90_clear 不能由单张 T 唯一推出。如果后续要做三通道偏振恢复，应作为 auxiliary head，而不是主链路。

7. 不要过度声称语义和深度。

当前模型没有真实语义标签，也没有真实深度监督。因此 PObjHead 不应在代码注释里强称为 semantic segmentation branch，PScatHead 也不应强称为 depth estimation branch。

更准确的命名是：

PObjHead: structure-aware object reflection parameter head

PScatHead: smooth scattering field parameter head

8. 保持数值稳定。

必须使用 delta 和 eps。

delta 用于保证 P_scat > P_obj + delta。

eps 用于避免除零。

推荐默认：

delta = 0.03

eps = 1e-6

residual_scale = 0.1

9. 代码应有类型注解。

例如：

def forward(self, x: torch.Tensor) -> torch.Tensor:

10. 不要引入额外依赖。

第一版只允许依赖 PyTorch。不要使用 timm、einops、opencv、scikit-image 等额外库，除非用户明确要求。


实现顺序

第一步：实现 models/blocks.py。

第二步：实现 models/encoder.py。

第三步：实现 models/heads.py。

第四步：实现 utils/stokes.py。

第五步：实现 models/physics.py。

第六步：实现 models/refine.py。

第七步：实现 models/polar_net.py。

第八步：实现 losses/polar_losses.py。

第九步：实现 test_forward.py。

每完成一步，都要用随机张量检查输入输出尺寸。不要等所有文件写完后才测试。

质量标准

一个合格实现必须满足：

1. python test_forward.py 可以直接运行。

2. 所有关键输出尺寸正确。

3. loss.backward() 可以正常执行。

4. P_scat - P_obj 的最小值大于等于 delta。

5. 没有 NaN 或 Inf。

6. 代码结构清晰，初学者能看懂。

7. 每个模块职责单一。

8. 不包含未使用的大型复杂模块。

9. 不改变项目核心物理链路。

10. 不混淆强度图恢复和三角度偏振图恢复。

最终提醒

本项目当前阶段的目标不是写一个“最强网络”，而是写一个“最清楚、最稳妥、最容易验证物理假设的网络”。

优先级顺序是：

第一，可运行。

第二，尺寸正确。

第三，数值稳定。

第四，模块清晰。

第五，便于消融。

第六，性能提升。

不要为了可能的性能提升牺牲可解释性和可调试性。

# T0 / T1 与 ONNX 算子对照

核对日期：2026-10-28。

## 1. 范围与结论

- 项目侧以当前源码的通用指令契约为准：**T0 31 个，T1 21 个，共 52 个不同操作名**。CPU / DirectX 和 FP16 / FP32 重载不重复计数。
- 不计入模型专用 Specialized 算子、逻辑图节点或尚未实现的模型声明。比如模型侧的 attention / RoPE 不代表通用 T0 / T1 已有相应算子。
- ONNX 侧以核对时 [官方在线算子目录](https://onnx.ai/onnx/operators/index.html) 的默认域 `ai.onnx`（schema 中记为 `""` / main）为准，共 **204 个不同算子名**；不计 `ai.onnx.ml`、训练预览域及 ONNX Runtime 的厂商扩展。
- 在线文档跟随开发更新，不等于某个已发布版本或某个 runtime 的完整支持清单。尤其 `SwiGLU` 标为 **opset 28**，旧 opset 需要展开；本文不是某个固定 opset 的兼容性认证。

| 对比维度 | ONNX | 当前项目 T0 / T1 |
|---|---|---|
| 定位 | 模型交换的标准图算子，覆盖广泛模型与数据类型 | 面向执行的基础指令和预定义融合，重点覆盖当前推理路径 |
| 共同能力 | 逐元素算术、矩阵乘法、归约、索引、形状操作、部分归一化与激活 | 有对应能力，但形状、精度、参数和副作用契约通常更具体 |
| ONNX 有、T0 / T1 没有独立对应项 | 卷积、池化、Softmax、LayerNorm、通用转置/拼接、比较逻辑、量化、控制流、序列等 | 不能由“其他层存在相关实现”推断为通用指令已支持 |
| 项目有、ONNX 没有直接对应的独立标准项 | 通常需用标准节点组合表达 | `rsqrt`、`square`、逐 head 外积、区域复制、残差 RMS 融合、大部分 pointwise 融合、有效行控制协议 |
| 不应误判为项目特有 | `Gemm`、`RMSNormalization`、`Swish`、新文档中的 `SwiGLU` | 分别对应 Affine、RMSNorm、SiLU、SwiGLU 的数值语义，仍需契约适配 |

**“特有”主要指独立算子或执行契约特有，不意味着另一方无法表达相同数学计算。**
下表中的“对应”也不等于无需转换即可互换，更不表示项目已经有 ONNX 导入/导出支持。

## 2. 全部 T0 对照（31 项）

“对应/特化”表示 ONNX 有相同数值操作或更通用的标准算子；“组合/协议特有”表示没有直接匹配的独立标准算子。

| 项目 T0 算子 | ONNX 对应 / 表达方式 | 归类与主要差异 |
|---|---|---|
| `core.copy` | `Identity` | 数值对应；项目显式写目标缓冲区，ONNX 不保证物理复制 |
| `core.add` | `Add` | 对应；不能据此推断覆盖 ONNX 全部广播和类型 |
| `core.subtract` | `Sub` | 对应；名称不同 |
| `core.multiply` | `Mul` | 对应；名称不同 |
| `core.divide` | `Div` | 对应；类型和浮点行为需适配 |
| `core.maximum` | `Max` | 对应；项目为二元，ONNX 可接受多个输入；NaN 行为需另核 |
| `core.exp` | `Exp` | 对应 |
| `core.tanh` | `Tanh` | 对应 |
| `core.sigmoid` | `Sigmoid` | 对应 |
| `core.rsqrt` | `Sqrt` → `Reciprocal` | **项目独立原语特有**；目录无独立 `Rsqrt` |
| `core.square` | `Mul(x,x)` 或 `Pow(x,2)` | **项目独立原语特有**；目录无独立 `Square` |
| `core.relu` | `Relu` | 对应 |
| `core.reduce-sum` | `ReduceSum` | 特化：项目对输入整体归约；ONNX 可指定 axes / keepdims |
| `core.reduce-mean` | `ReduceMean` | 特化：项目对输入整体归约 |
| `core.mat-vec` | `MatMul` | 特化为矩阵 × 向量；混合 FP16 权重 / FP32 激活时需显式精度适配 |
| `core.matrix-multiply` | `MatMul`，转置时加 `Transpose`；也可用无偏置 `Gemm` | 特化：rank-2，带独立转置属性；不是完整 N-D `MatMul` |
| `core.bias-add` | `Add` | 特化：按末维重复加 bias |
| `core.gather-row` | `Gather(axis=0)`；混合精度时加 `Cast` | 特化：单个 Int32 索引取整行 |
| `core.tensor.fill` | `ConstantOfShape`，静态情形也可为 `Constant` | 特化：项目由目标描述提供形状，有限浮点填充值为属性 |
| `core.tensor.cast-f16-f32` | `Cast(to=FLOAT)` | 特化：只提供 FP16 → FP32，不是通用类型转换 |
| `core.tensor.reshape` | `Reshape` | 数值/形状对应；项目 CPU 实现复制数据，ONNX 表达值与形状，不规定物理复制 |
| `core.tensor.slice` | `Slice` | 特化：单轴、非负 start、正 length；没有完整多轴/步长/负索引契约 |
| `core.tensor.broadcast` | `Expand` | 广播语义对应；需按实际形状约束适配 |
| `core.tensor.batched-mat-vec` | `Unsqueeze` → `MatMul` → `Squeeze` | `MatMul` 的批量矩阵 × 向量特化 |
| `core.tensor.reduce-last-sum` | `ReduceSum(axes=[-1])` | 末维归约特化；需匹配输出形状 / keepdims |
| `core.tensor.reduce-last-mean` | `ReduceMean(axes=[-1])` | 同上 |
| `core.tensor.head-outer` | `Einsum("hi,hj->hij")`，或两侧 `Unsqueeze` 后 `Mul` | **项目独立原语特有**：按 head 做外积 |
| `transformer.argmax` | 展平 → `ArgMax` → `Cast(INT32)` | 特化：全输入取首个最大索引，项目输出 Int32，ONNX 输出 Int64；项目另规定忽略 NaN、全 NaN 返回 0，不能盲目等同 |
| `transformer.embedding-gather-batch` | `Gather(axis=0)` → `Cast(FLOAT)` | 固定 FP16 表、Int32 索引、FP32 输出的索引/转换组合 |
| `transformer.copy-embedding-rows` | `Slice` + `ScatterND` 等，或切分后 `Concat` | **项目区域写入契约特有**：复制输入前缀行到已有目标的指定行区间，其他行保留 |
| `transformer.batch-shared-matvec` | 权重 `Cast` / `Transpose` + `MatMul`；有效区间另切片/合并 | **项目执行协议特有**：共享 FP16 权重，`control[1]` 控制有效行，未激活目标行不写 |

## 3. 全部 T1 对照（21 项）

公式中 `a,b,c,d` 是输入张量；`sigmoid`、`exp`、`relu` 按元素计算。
Pointwise 契约要求 FP32、dense、相同非空形状、输出不与输入别名；ONNX 的可表达性不能替代这些适配检查。

| 项目 T1 算子 | 数值含义 | ONNX 对应 / 表达方式 | 是否项目特有 |
|---|---|---|---|
| `add-rsqrt` | `1/sqrt(a+b)` | `Add` → `Sqrt` → `Reciprocal` | 是，独立融合项 |
| `maximum-rsqrt` | `1/sqrt(max(a,b))` | `Max` → `Sqrt` → `Reciprocal` | 是，独立融合项 |
| `multiply-add` | `a*b+c` | `Mul` → `Add` | 是，独立融合项；不应假设单次舍入 FMA |
| `add-multiply-add` | `(a+b)*c+d` | `Add` → `Mul` → `Add` | 是，独立融合项 |
| `multiply-multiply-add` | `(a*b)*c+d` | `Mul` → `Mul` → `Add` | 是，独立融合项 |
| `multiply-add-multiply` | `(a*b+c)*d` | `Mul` → `Add` → `Mul` | 是，独立融合项 |
| `difference-mix` | `b+(a-b)*c` | `Sub` → `Mul` → `Add` | 是，独立融合项 |
| `multiply-add-subtract` | `(a*b+c)-b` | `Mul` → `Add` → `Sub` | 是，独立融合项 |
| `multiply-self-sigmoid` | `a*sigmoid(a)` | `Swish(alpha=1)`，opset ≥ 24；旧版本为 `Sigmoid` + `Mul` | **不是数值特有**，即 SiLU / Swish 特化 |
| `add-sigmoid` | `sigmoid(a+b)` | `Add` → `Sigmoid` | 是，独立融合项 |
| `exp-subtract-exp` | `exp(b-exp(a))` | `Exp` → `Sub` → `Exp` | 是，独立融合项 |
| `sigmoid-multiply-exp` | `exp(b*sigmoid(a))` | `Sigmoid` → `Mul` → `Exp` | 是，独立融合项 |
| `relu-square` | `relu(a)^2` | `Relu` → `Mul(x,x)` | 是，独立融合项 |
| `core.affine` | `op(A)*op(B)+bias` | `Gemm(alpha=1,beta=1)` | **不是数值特有**；项目 bias 仅 `[N]`，ONNX C 更通用；混合存储类型需 Cast |
| `transformer.rms-norm` | `x/sqrt(mean(x²)+epsilon)*weight` | `RMSNormalization`，opset ≥ 23 | **不是数值特有**；项目为展平整体归一化，可对应 axis=0，需匹配权重形状 |
| `transformer.residual-rms-norm` | `updated=hidden+residual`，再 RMSNorm，输出两者 | `Add` → `RMSNormalization`，同时暴露 Add 结果 | 是，双输出残差融合契约 |
| `transformer.swiglu` | 将 `gate_up` 分成连续两半，`gate*sigmoid(gate)*up` | `Split` → `SwiGLU(alpha=1)`，opset ≥ 28；旧版 `Split` + `Sigmoid` + 两次 `Mul` | **不是数值特有**；项目另融合 packed 输入拆分 |
| `transformer.scaled-add` | `input+scale*update`，`scale>0` 且有限 | 标量 `Constant` + `Mul` → `Add` | 是，独立融合及属性约束；不是新数学操作 |
| `transformer.batch-rms-norm` | 对有效行逐行 RMSNorm | 有效行切片 → `RMSNormalization(axis=-1)` → 合并 | 是，有效行/目标保留协议特有，RMS 数值计算不特有 |
| `transformer.batch-residual-rms-norm` | 有效行残差相加及 RMSNorm，双输出 | 切片 → `Add` → `RMSNormalization` → 合并 | 是，融合、双输出及执行协议特有 |
| `transformer.batch-swiglu` | 有效行逐行拆分 gate/up 并 SwiGLU | 切片 → `Split` → `SwiGLU` 或基础节点组合 → 合并 | 是，有效行/目标保留协议特有，SwiGLU 数值计算不特有 |

### 有效行与原地目标不能忽略

上述四个带 `control` 的 batch 算子（T0 一个、T1 三个）只使用 `control[1]`：
CPU 实现将其截断到 `[0,B]`，`control[0]` 被忽略，没有位置或 KV cache 语义。
未激活行保持目标缓冲区原内容。

ONNX 通常采用无显式目标缓冲区的值语义。为了准确表示“未写区域保持旧值”，
应把旧目标内容作为额外图输入，再通过切片/拼接或 scatter 合成新值；
不能只用一个普通批量 `MatMul` / RMSNorm / SwiGLU 替代全部执行语义。

## 4. ONNX 有、通用 T0 / T1 没有独立对应项

下面是 **180 个默认域算子名的完整分组**，不是“项目绝对无法计算”的清单。
例如 `Sqrt`、`Reciprocal`、`Pow(x,2)` 有的情形可以组合或特化，但没有同等通用契约；
`Transpose` 也只在矩阵乘法等局部属性中出现，不能算独立通用转置指令。
某些 Specialized 或更高层逻辑可能具有相关能力，不在本次统计范围。

从 204 项中排除的 24 个已有对应/特化项是：
`Add`, `ArgMax`, `Cast`, `ConstantOfShape`, `Div`, `Exp`, `Expand`, `Gather`,
`Gemm`, `Identity`, `MatMul`, `Max`, `Mul`, `RMSNormalization`, `ReduceMean`,
`ReduceSum`, `Relu`, `Reshape`, `Sigmoid`, `Slice`, `Sub`, `SwiGLU`, `Swish`, `Tanh`。
这 24 项不是完整 ONNX schema 支持数，也不是导入兼容率。

| 类别 | ONNX 算子（当前 T0 / T1 无独立对应项） | 主要缺口 |
|---|---|---|
| 其他基础数学 | `Abs`, `Acos`, `Acosh`, `Asin`, `Asinh`, `Atan`, `Atanh`, `Ceil`, `Cos`, `Cosh`, `Erf`, `Floor`, `Log`, `Mod`, `Neg`, `Pow`, `Reciprocal`, `Round`, `Sign`, `Sin`, `Sinh`, `Sqrt`, `Tan` | 更完整的数学原语和一般幂运算 |
| 比较、逻辑、位运算与条件选择 | `And`, `BitShift`, `BitwiseAnd`, `BitwiseNot`, `BitwiseOr`, `BitwiseXor`, `Equal`, `Greater`, `GreaterOrEqual`, `IsInf`, `IsNaN`, `Less`, `LessOrEqual`, `Not`, `Or`, `Where`, `Xor` | 布尔张量、条件选择、整数位运算 |
| 更多激活与概率归一化 | `Celu`, `Elu`, `Gelu`, `HardSigmoid`, `HardSwish`, `Hardmax`, `LeakyRelu`, `LogSoftmax`, `Mish`, `PRelu`, `Selu`, `Shrink`, `Softmax`, `Softplus`, `Softsign`, `ThresholdedRelu` | 通用 Softmax 和激活族 |
| 更多归约、累计及统计 | `ArgMin`, `CumProd`, `CumSum`, `Mean`, `Min`, `ReduceL1`, `ReduceL2`, `ReduceLogSum`, `ReduceLogSumExp`, `ReduceMax`, `ReduceMin`, `ReduceProd`, `ReduceSumSquare`, `Sum`, `TopK` | 其他归约、累计、排序选取；`Mean` / `Sum` 是多输入逐元素算子，不是 ReduceMean / ReduceSum |
| 通用形状、重排与索引 | `Compress`, `Concat`, `DepthToSpace`, `Flatten`, `GatherElements`, `GatherND`, `NonZero`, `OneHot`, `Pad`, `Range`, `ReverseSequence`, `Scatter`, `ScatterElements`, `ScatterND`, `Shape`, `Size`, `SpaceToDepth`, `Split`, `Squeeze`, `TensorScatter`, `Tile`, `Transpose`, `Trilu`, `Unique`, `Unsqueeze` | 通用张量操纵和动态 shape；`Scatter` 为目录保留的历史项 |
| 更多矩阵/张量代数 | `Det`, `Einsum`, `GroupedMatMul` | 行列式、一般张量缩并、分组矩阵乘 |
| 卷积 | `CausalConvWithState`, `Col2Im`, `Conv`, `ConvTranspose`, `DeformConv` | 通用卷积、反卷积、可变形及有状态因果卷积 |
| 池化、视觉与采样 | `AffineGrid`, `AveragePool`, `CenterCropPad`, `GlobalAveragePool`, `GlobalLpPool`, `GlobalMaxPool`, `GridSample`, `ImageDecoder`, `LpPool`, `MaxPool`, `MaxRoiPool`, `MaxUnpool`, `NonMaxSuppression`, `Resize`, `RoiAlign`, `Upsample` | 图像处理、池化、采样、检测后处理；包含历史 `Upsample` |
| 其他归一化 | `BatchNormalization`, `GroupNormalization`, `InstanceNormalization`, `LRN`, `LayerNormalization`, `LpNormalization`, `MeanVarianceNormalization` | RMSNorm 之外的归一化族 |
| 注意力、位置编码与循环网络 | `Attention`, `GRU`, `LSTM`, `LinearAttention`, `RNN`, `RotaryEmbedding` | 通用标准契约；不把项目模型专用实现重复计入 T0 / T1 |
| 量化与整数矩阵/卷积 | `ConvInteger`, `DequantizeLinear`, `DynamicQuantizeLinear`, `MatMulInteger`, `QLinearConv`, `QLinearMatMul`, `QuantizeLinear` | ONNX 量化尺度、零点、整数计算契约；FP16 存储不等于量化算子 |
| 随机、常量与类型辅助 | `Bernoulli`, `BitCast`, `CastLike`, `Constant`, `EyeLike`, `Multinomial`, `RandomNormal`, `RandomNormalLike`, `RandomUniform`, `RandomUniformLike` | 随机数、一般常量/单位矩阵、位级转换和按参照类型转换 |
| 频域与音频基础处理 | `BlackmanWindow`, `DFT`, `HammingWindow`, `HannWindow`, `MelWeightMatrix`, `STFT` | 窗函数、频域转换和 Mel 滤波权重 |
| 字符串与文本预处理 | `RegexFullMatch`, `StringConcat`, `StringNormalizer`, `StringSplit`, `TfIdfVectorizer` | 字符串张量和文本特征处理 |
| 控制流、序列与可选类型 | `ConcatFromSequence`, `If`, `Loop`, `Optional`, `OptionalGetElement`, `OptionalHasElement`, `Scan`, `SequenceAt`, `SequenceConstruct`, `SequenceEmpty`, `SequenceErase`, `SequenceInsert`, `SequenceLength`, `SequenceMap`, `SplitToSequence` | ONNX 图级控制流、容器和类型；不是普通数值内核缺口 |
| 训练、损失与截断 | `Clip`, `Dropout`, `NegativeLogLikelihoodLoss`, `SoftmaxCrossEntropyLoss` | 截断、训练随机屏蔽及损失函数 |

## 5. 哪些才是“当前项目特有”

| 特有类型 | 项目项 | 判断 |
|---|---|---|
| 基础原语命名/粒度 | `core.rsqrt`, `core.square`, `core.tensor.head-outer` | ONNX 无直接同名同粒度标准项，但基础节点 / Einsum 可以表达 |
| 通用 pointwise 融合 | 除 `multiply-self-sigmoid` 外的 12 个 pointwise 项 | ONNX 标准通常保留为多个节点；runtime 可能内部融合，但不等于存在标准算子 |
| 残差与缩放融合 | `transformer.residual-rms-norm`, `transformer.scaled-add` | 项目定义的组合、输出和属性契约；没有新的不可表达数学能力 |
| 缓冲区局部更新 | `transformer.copy-embedding-rows` | 目的区域写入和保留其他区域，是显式执行契约 |
| 有效行控制 | `transformer.batch-shared-matvec`, `transformer.batch-rms-norm`, `transformer.batch-residual-rms-norm`, `transformer.batch-swiglu` | `control[1]`、不写非活动行等协议是项目特色 |
| 有对应标准项但接口更具体 | MatVec / BiasAdd / GatherRow、末维归约、FP16→FP32、Affine、RMSNorm、SiLU、packed SwiGLU 等 | 不宜宣称“ONNX 没有”；属于标准操作的特化或适配组合 |

总结：**ONNX 的优势是标准能力广度；本项目的特色是面向当前推理执行路径的特化、融合、混合精度存储和缓冲区/有效行协议，而不是大量 ONNX 无法表达的新数学算子。**

## 6. 证据来源

项目源码（优先于可能过期的架构说明）：

- [T0 原语 ID](../src/SharpInference.Instructions.Tier0/PrimitiveOperations.cs)
- [T0 张量 ID](../src/SharpInference.Instructions.Tier0/TensorOperations.cs)
- [T0 27 项清单与签名](../src/SharpInference.Instructions.Tier0/TierZeroInstruction.cs)
- [T0 4 项索引/共享矩阵契约](../src/SharpInference.Instructions.Tier0/TierZeroTensorInstructionSet.cs)
- [T1 13 项 pointwise 融合的精确公式](../src/SharpInference.Instructions.Tier1/TierOnePointwiseCatalog.cs)
- [T1 Affine 契约](../src/SharpInference.Instructions.Tier1/TierOneAffineInstruction.cs)
- [T1 7 项归一化/激活融合契约](../src/SharpInference.Instructions.Tier1/TierOneNormalizationInstructionSet.cs)
- [T0 CPU 索引与有效行语义](../src/SharpInference.Instructions.Tier0.CPU/CpuTensorNumerics.cs)
- [T1 CPU 数值与有效行语义](../src/SharpInference.Instructions.Tier1.CPU/CpuNormalizationNumerics.cs)

ONNX 官方：

- [完整算子目录](https://onnx.ai/onnx/operators/index.html)
- [Gemm：转置、alpha/beta 和 C 广播](https://onnx.ai/onnx/operators/onnx__Gemm.html)
- [ArgMax：Int64 输出和轴语义](https://onnx.ai/onnx/operators/onnx__ArgMax.html)
- [RMSNormalization：自 opset 23](https://onnx.ai/onnx/operators/onnx__RMSNormalization.html)
- [Swish：自 opset 24](https://onnx.ai/onnx/operators/onnx__Swish.html)
- [SwiGLU：自 opset 28，两个独立输入](https://onnx.ai/onnx/operators/onnx__SwiGLU.html)

# SharpInference.Instructions 一文件一类型重构计划

## 1. 目标与范围

将 [SharpInference.Instructions](../src/SharpInference.Instructions) 项目的手写源码整理为
“一个顶层类型一个文件”，文件名与类型名一致。

- 范围仅限此基础框架项目，不扩展到 `SharpInference.Instructions.Tier0.*`、
  `SharpInference.Instructions.Tier1.*`、模型实现或测试项目。
- “类型”包括 class、record、interface、enum、struct；不能只拆 class，
  而继续把多个公开 record 和接口混在同一个文件中。
- 所有文件继续放在项目根目录，保持 `SharpInference.Instructions` 命名空间。
  本轮不新增分类子目录或子命名空间，避免同时引入另一套组织规则。
- 不修改类型名、可见性、继承关系、构造函数、方法签名、默认值和实现逻辑。
- 不拆分单个类型的职责，不引入 partial、兼容层或新抽象。
- 本文是计划，本轮不实施代码拆分。

## 2. 现状

当前项目有 **9 个手写 C# 文件、38 个顶层类型**，没有需要迁出的嵌套类型。
其中 5 个文件包含多个类型：

| 当前文件 | 顶层类型数 | 处理方式 |
|---|---:|---|
| [InstructionCollection.cs](../src/SharpInference.Instructions/InstructionCollection.cs) | 15 | 全部迁入对应类型名文件，删除旧聚合文件 |
| [InstructionCatalog.cs](../src/SharpInference.Instructions/InstructionCatalog.cs) | 7 | 全部迁入对应类型名文件，删除旧聚合文件 |
| [InstructionExecutionConfiguration.cs](../src/SharpInference.Instructions/InstructionExecutionConfiguration.cs) | 4 | 保留同名基类，其余类型迁出 |
| [InstructionOptimization.cs](../src/SharpInference.Instructions/InstructionOptimization.cs) | 5 | 全部迁入对应类型名文件，删除旧聚合文件 |
| [GraphInstructionBinding.cs](../src/SharpInference.Instructions/GraphInstructionBinding.cs) | 3 | 保留同名 record，其余类型迁出 |
| [InstructionPrecision.cs](../src/SharpInference.Instructions/InstructionPrecision.cs) | 1 | 改名为 `InstructionPrecisionCompatibility.cs` |
| [InstructionServices.cs](../src/SharpInference.Instructions/InstructionServices.cs) | 1 | 保持不变 |
| [SourceInstructionRecorder.cs](../src/SharpInference.Instructions/SourceInstructionRecorder.cs) | 1 | 保持不变 |
| [TargetInstructionCollection.cs](../src/SharpInference.Instructions/TargetInstructionCollection.cs) | 1 | 保持不变 |

完成后应为 **38 个手写 C# 文件、38 个顶层类型**。

## 3. 完整拆分清单

下列清单中的每个类型均对应一个 `<类型名>.cs` 文件，位置为项目根目录。

### 3.1 指令契约、参数、记录与注册（原 InstructionCollection.cs，15 个）

| 类型 | 种类 |
|---|---|
| `InstructionSynchronization` | enum |
| `InstructionCollectionDescription` | record |
| `InstructionPort` | record |
| `InstructionSignature` | record |
| `InstructionIndexBound` | record |
| `InstructionParameter` | abstract record |
| `InstructionTensorParameter` | record |
| `InstructionAttributeParameter` | record |
| `InstructionHelper` | record |
| `InstructionRecording` | class |
| `IInstructionRecorder` | interface |
| `Instruction` | abstract class |
| `IInstructionCollectionProvider` | interface |
| `InstructionAdaptationException` | class |
| `InstructionRegistry` | class |

`Instruction` 与 `InstructionRegistry` 虽仍相对较长，但各自已满足单类型要求。
本轮完整保留其方法，不进一步拆成校验器、索引器或 partial 文件。

### 3.2 目录与发现契约（原 InstructionCatalog.cs，7 个）

| 类型 | 种类 |
|---|---|
| `InstructionCategory` | enum |
| `InstructionAttributeDescription` | record |
| `InstructionCatalogRow` | record |
| `InstructionParameterRow` | record |
| `InstructionSignatureRow` | record |
| `IInstructionProvider` | interface |
| `IInstructionCatalog` | interface |

保持 `IInstructionProvider` 的 marker 接口身份及原声明方式，
不让目录或目标过滤器变成扫描目标。

### 3.3 执行配置（原 InstructionExecutionConfiguration.cs，4 个）

| 类型 | 种类 |
|---|---|
| `InstructionImplementationId` | record |
| `InstructionExecutionConfiguration` | abstract record |
| `CpuInstructionExecutionConfiguration` | record |
| `D3D12InstructionExecutionConfiguration` | record |

CPU/D3D12 配置仍属于基础框架契约，不迁入具体后端实现项目。

### 3.4 优化能力（原 InstructionOptimization.cs，5 个）

| 类型 | 种类 |
|---|---|
| `InstructionBenefitKind` | enum |
| `InstructionOperandDescription` | record |
| `InstructionOptimizationCapability` | class |
| `IInstructionOptimizationProvider` | interface |
| `IInstructionFusionDefinition` | interface |

保留枚举的 `[Flags]` 特性、优化能力构造校验和 `TryAdapt` 委托行为。

### 3.5 图绑定（原 GraphInstructionBinding.cs，3 个）

| 类型 | 种类 |
|---|---|
| `GraphInstructionBinding` | record |
| `GraphInstructionDispatchContext` | record |
| `IGraphInstructionProvider` | interface |

保留 dispatch 委托类型、可空参数及 read/write 端口约定。

### 3.6 已经是单类型的文件（4 个）

- `InstructionPrecisionCompatibility`：仅将旧文件改名，保持精度比较逻辑。
- `InstructionServices`：保持文件和实现不变。
- `SourceInstructionRecorder`：保持文件和实现不变。
- `TargetInstructionCollection`：保持文件和实现不变。

## 4. 实施步骤

### 步骤一：锁定基线

1. 检查工作区，保留现有未提交改动，不重置或覆盖其他工作。
2. 记录当前 38 个类型的声明、公开成员及所在文件。
3. 运行下文的构建、目标测试和 CPU 示例，区分已有问题与重构引入的问题。
4. 若实施前新增或删除了类型，更新清单后再迁移，避免以过期数量验收。

### 步骤二：执行机械拆分

1. 拆分图绑定、目录、执行配置和优化能力文件。
2. 拆分 `InstructionCollection.cs`，完整迁移 15 个类型。
3. 将 `InstructionPrecision.cs` 改名。
4. 类型的 XML 文档、特性和声明整体迁移到对应文件；不要丢掉贴在声明前的注释。
5. 为各文件保留实际需要的显式 `using`，继续采用 file-scoped namespace、
   nullable 和项目已有格式，不增加 `global using`。
6. 删除迁移后已无类型的 3 个旧聚合文件，不留空壳或重复定义。

上述批次是执行顺序，不代表修改类型依赖；建议作为同一结构性变更提交，
避免夹杂行为修改。

### 步骤三：检查相关引用与文档

- [项目文件](../src/SharpInference.Instructions/SharpInference.Instructions.csproj)
  使用 SDK 默认源码包含机制，没有显式逐文件 `Compile` 清单，
  预期无需改动项目引用、包依赖或解决方案。
- 当前针对旧聚合文件名的源码、项目配置及 Markdown 文本搜索未发现匹配；
  实施时重新检查相关引用，若存在按路径定位的文档或工具配置，仅更新这些路径。
- 在 [instruction-architecture.md](./instruction-architecture.md)
  补充基础框架采用一文件一顶层类型的组织规则，不改写已有架构和运行链路。
- 本计划中的“原文件”链接是实施前定位入口；完成实施后更新为最终文件链接或纯历史名称，
  避免产生悬空链接。

### 步骤四：验证与验收

先执行结构检查，再运行构建、行为测试和真实执行示例。
只有出现与拆分相关的异常时，才扩大检查或测试范围。

## 5. 验证方案

### 5.1 结构与 API 检查

- 使用 C# 语法树统计项目手写源码，排除 `bin`、`obj` 和生成文件；
  每个文件恰好一个顶层类型，文件名与类型名一致。
- 当前基线下，类型数与文件数都必须为 38，类型全名集合保持一致。
- 对比迁移前后的类型声明与成员语法，允许文件路径、必要的 `using` 和空白变化；
  不允许成员逻辑、签名、属性、特性或默认值发生变化。
- 检查没有重复类型、遗留聚合文件、新增 partial 或命名空间变化。
- 执行 `git diff --check` 检查空白问题。

结构检查可以使用验证阶段的临时工具，不为本次机械整理新增长期依赖或分析器。

### 5.2 构建与目标回归

在仓库根目录执行：

```powershell
dotnet build src\SharpInference.Instructions\SharpInference.Instructions.csproj --no-restore
dotnet test src\SharpInference.Tests\SharpInference.Tests.csproj --no-restore --filter "FullyQualifiedName~InstructionDiscoveryTests|FullyQualifiedName~InstructionContractTests|FullyQualifiedName~PortableTransformerInstructionTests|FullyQualifiedName~InstructionPrecisionExecutionTests"
dotnet run --file scripts\Tier0CpuExample.cs
```

- 基础项目构建验证所有独立文件的 `using` 与类型依赖。
- 测试命令同时编译消费项目，覆盖 DI 扫描幂等性、目录契约、所有权校验、
  签名适配、源码生成以及 CPU 数值执行；发现探针由测试项目引用构建。
- 精度执行测试包含 DXC 编译；DXC/运行环境问题须明确报告，不能算作通过。
  DXC 编译也不能代替真实 GPU 设备数值验证。
- CPU 示例应仍输出 `[11, 22, 33, 44]` 和 `tier0-cpu-example-ok`。
- 只有缺少已声明依赖导致验证失败时才恢复依赖，不增加包。
- 如发现消费者构建异常或目标回归不足以定位问题，再执行解决方案构建；
  不默认运行依赖外部模型的完整推理或 GPU 性能矩阵。

## 6. 关键风险与不变条件

| 风险 | 必须保持的条件 |
|---|---|
| 拆分时遗漏或重复声明 | 38 个类型完整保留，程序集身份和类型全名不变 |
| 公开 record 构造参数变化 | 参数顺序、名称、可空性、默认值及继承关系不变 |
| 发现行为发生漂移 | marker 接口、DI singleton 注册与扫描规则不变 |
| 目录聚合行为变化 | 所有权、清单完整性、排序、精度与异常行为不变 |
| 记录和编译依赖丢失 | helper、同步信息、程序集 references 和生成源码逻辑不变 |
| 误将结构整理扩大为架构改造 | 不重构注册流程、后端选择、融合策略或校验算法 |
| 误覆盖工作区其他改动 | 仅改目标项目的文件组织及直接相关文档 |

## 7. 完成标准

1. 一文件一顶层类型且文件名匹配，当前基线 38/38。
2. 原有 API、类型身份和行为保持不变。
3. 基础项目构建、目标回归和 CPU 示例通过，环境限制单独记录。
4. 必要文档链接和组织说明更新完成。
5. 未修改其他 Instructions 实现项目，未引入新依赖或无关逻辑变更。

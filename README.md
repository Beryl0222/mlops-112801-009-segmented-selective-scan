# 状态空间模型交换

导出分组状态、滚动声学输入及续流边界。

数据为合成记录，不依赖设备或在线服务。字段和单位见《交换约定》。
数据文件为 `fixtures/stream_state.json`。

## 算子包 `ssm_swap`

可替换模型参数与时间切分的选择性扫描与续流算子，纯 Python + NumPy 2.2。

* `ssm_swap.models` —— `SSMModel` / `SSMGroup`，分组对角 pole、模型初态与身份指纹；
  宽度相同但 pole 不同的两个模型指纹不同，不能拼接。
* `ssm_swap.events` —— `observed` / `elapse` / `reset` / `unknown` 四类事件，
  binary16 输入字段在入口统一提升到 binary64；pole 与计算状态至少 binary64。
* `ssm_swap.numerics` —— 分段常值精确转移
  `x' = exp(pole·dt)x + (exp(pole·dt)−1)/pole·drive`（pole=0 取 dt）。
  长时距衰减干净归零不溢出；近零 pole 用 `expm1` + 泰勒级数避免消减；
  附 binary128 高精度顺序参考 `reference_sequential` / `reference_readout`。
* `ssm_swap.scan` —— 分块仿射扫描。逐帧映射 `x→Ax+b` 在块内向量复合，
  块间按结合律复合，可注入 `Executor` 真实并行；切块方式不改变结果与身份。
* `ssm_swap.streaming` —— 低延迟续流 `continue_stream`，与批量路径同一算子、
  同一误差与帧位置契约；强制校验模型指纹、流/组、相邻帧位置与前缀链接。
* `ssm_swap.state` —— `ContinuationState` 续流边界（可 JSON 序列化），
  前缀只依赖规范事件锚点（模型初态或 reset 帧号 + 段末帧号），与切块/调用次数无关。
* `ssm_swap.workspace` —— `WorkspaceBudget` 活跃工作区记账；常驻续流状态与
  被要求输出的窗口结果可登记为 exempt，长流不保存每帧全状态。
* `ssm_swap.synthetic` —— PCG64(seed, 流号, 区间编号) 合成帧源与 `run_load`
  长流分块压力场景（每 9977 帧 reset、每 2724 帧 elapse、每 4765 帧 unknown 可补齐）。
* `ssm_swap.audit` —— 维护审计 CLI：pending 帧、续流边界、模型身份与高精度误差。

### 契约要点

* `unknown`/缺帧截断连续性，跨越它的状态与读出不提前确认（结果中 `certified=False`）；
  补齐该帧后可重建更早段的连续性。
* `elapse` 是 drive=0 的已知推进，只保留演化、无声学向量。
* `reset` 不推进时间，以模型初态开启全新可认证段，与早先缺帧脱钩，
  且只影响本流本组，不波及其他流。
* 读出 `gate·Σ Re(output·x_after)`，共轭对贡献两份、实 pole 一份。
* 数值目标：绝对 1e-8、相对 1e-7（任一满足即合规）。

### 最小示例

```python
import ssm_swap as ss

models = ss.load_models(payload)                 # payload 为交换 JSON
events = ss.events_from_payload(payload, models)
result = ss.run_scan(
    models["X"], events,
    requested_frames={("red", "slow"): [0, 2, 4]},
    chunk_sizes=(2, 1, 1, 1),
)
entry = result.continuation("red", "slow")       # 可序列化的续流边界
next_result = ss.continue_stream(models["X"], entry, new_strip_events)
```

### 维护审计

```
python -I -c "import sys; sys.path.insert(0,'.'); \
  from ssm_swap.audit import main; main(['fixtures/stream_state.json','--load-scale'])"
```

## 运行测试

使用 Python 3.11。未预装依赖时先 `python -m pip install -r requirements.txt`。
在项目根目录：

```
python -I -m unittest discover -s tests -v
```

## 做了什么
<一句话>

## 为什么需要
<下游谁用；缺了会怎样>

## 关键设计与 trade-off
- 选择：<X>。备选：<Y>。选 X 是因为 <…>，代价是 <…>。
- 对照：reference 的做法 <…>；llama.cpp/ggml 的做法 <…>；我保留的简化 <…>。

## 失败语义
<出错时状态保证到哪一级，有哪条测试证明>

## 如何验证
```bash
cmake -S . -B build && cmake --build build -j && ctest --test-dir build --output-on-failure
```
<贴关键输出 / 测试数>

## 已知限制
<没做的、故意简化的>

## 想请老师判断的一个问题
<一个具体问题，见 §5.2>

## AI 辅助说明
<哪部分由 AI 生成，我 review 了什么>

# Historical workflow boundary

The frozen Nanbeige/NMC campaigns, original release builder and Hyperstack
controllers remain in the [model-development repository](https://github.com/No1Joycia/grc-model-eval/tree/handoff/qoherent-v1).
Their environments and artifacts are separate from this reusable engine. Do not
install their old dependencies into GRC-Agent or this controller environment.

## Environment boundary found during handoff checks

Historical `training/tests` and `experiments/tests` failed when explored with the
modern Transformers environment (three errors and one dependent failure). Their
frozen runtime differs. Those scripts are not included here; the handoff does not
claim that the historical runtime was newly requalified. The original integration
record preserves that observation.

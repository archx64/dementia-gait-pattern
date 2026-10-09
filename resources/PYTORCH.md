The biggest gains come from writing PyTorch code yourself rather than consuming more content. Text-based resources work well for that, because you can read a bit, close the page, and rebuild it from a blank file. Which resource helps most depends on which kind of skill you want to build, so here they are by goal.

### 1. Fluency with tensors (shapes, broadcasting, indexing)

This is where most day-to-day PyTorch pain comes from, like the device mismatch you just ran into.

- **[Tensor Puzzles](https://github.com/srush/Tensor-Puzzles)** are short challenges where you reimplement functions like `cumsum`, `outer`, and `diag` in one line, without loops. Each puzzle takes a few minutes, and after the whole set, broadcasting feels natural.
- **[einops](https://einops.rocks/)** is a library and tutorial for rearranging dimensions with readable patterns like `rearrange(x, 'b t j c -> b (t j) c')`. It's very useful with pose data shaped (batch, time, joints, coords).

### 2. Understanding what happens under the hood

- **[micrograd](https://github.com/karpathy/micrograd)** is a complete autograd engine in about 150 lines of Python. Read it, then write your own version. Afterward, `loss.backward()` stops feeling like magic.
- **[PyTorch internals](https://blog.ezyang.com/2019/05/pytorch-internals/)** is a long post by a PyTorch core developer on how tensors, strides, views, and dispatch actually work.
- **[The official docs on custom `autograd.Function`](https://pytorch.org/docs/stable/notes/extending.html)** cover writing your own backward pass and checking it with `torch.autograd.gradcheck`.

### 3. Building complete models and training pipelines

- **[learnpytorch.io](https://www.learnpytorch.io/)** is a free online book that takes you from tensors to complete projects. It covers custom datasets, transfer learning, and experiment tracking, all with code.
- **[Dive into Deep Learning](https://d2l.ai/)** is a free interactive textbook. Every concept comes with runnable PyTorch code, and the chapters go deeper than most tutorials.
- **[The official tutorials](https://pytorch.org/tutorials/)** include the recipes and the **[Performance Tuning Guide](https://pytorch.org/tutorials/recipes/recipes/tuning_guide.html)**. These matter once you care about speed: mixed precision, `torch.compile`, and the profiler.

### 4. Implementing models from papers

- **[The Annotated Transformer](https://nlp.seas.harvard.edu/annotated-transformer/)** walks through the "Attention Is All You Need" paper line by line, with working code alongside the text.
- **[nanoGPT](https://github.com/karpathy/nanoGPT)** and **[LLMs-from-scratch](https://github.com/rasbt/LLMs-from-scratch)** are clean, readable implementations of real models.
- **[timm](https://github.com/huggingface/pytorch-image-models)** is production-quality code worth reading to see how experienced engineers structure models, training scripts, and configs.

### 5. Theory, if you want the "why"

- **[Understanding Deep Learning](https://udlbook.github.io/udlbook/)** by Simon Prince is a free PDF. It's modern and clearly written, and comes with notebooks.

### A project that ties it together

A project from your own domain will teach you more than any course. For example, with gait keypoint data:

1. Write a `Dataset` for variable-length pose sequences, plus a custom `collate_fn` that pads them into batches.
2. Train a small 1D-CNN or GRU baseline, with a proper train/val split, seeding, and checkpointing.
3. Implement a temporal transformer or ST-GCN directly from the paper, without looking at the official code until you're stuck.
4. Add the engineering layer: `torch.autocast` for mixed precision, `torch.compile`, and `torch.profiler` to find what's actually slow.
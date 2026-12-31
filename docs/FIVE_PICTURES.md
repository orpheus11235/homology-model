# Machine learning in five pictures

Written by Claude for a reader who knows topology and no machine learning. The experiments use only these ideas. A longer version is the [crash course](CRASH_COURSE.md).

**1. A network is a map with adjustable numbers.** It is a formula with many free numbers in it, called parameters. *Training* means
showing it an example, comparing its guess with the true answer, and moving every parameter a little in the direction that
makes the guess better (gradient descent). Nobody tells it how to find the answer.

![Training loop: surface to network to guess, compare with the true answer, nudge the numbers](../figures/training.svg)

**2. A transformer is one kind of network, made for sets of things.** Here the things are the vertices of a surface. Each vertex gets
a vector, called a *token*. A *layer* first lets the tokens exchange information (attention), then changes each one on its own
(neurons). After the last layer the vectors are added up and the answer is read from the sum. In topologist's terms, every
step before the sum is equivariant under permuting the tokens, and the sum makes the result invariant.

![A transformer: tokens, attention, neurons, repeated six times, then a sum](../figures/transformer.svg)

**3. An attention head is one channel for exchanging information.** For each vertex *v*, the head gives every vertex *u* a percentage
p(v,u), and *v* receives the weighted average of what they send. The percentages are computed from the vectors themselves, so the
network learns *whom to listen to*. As a formula, head *h* adds to the vector of *v*:

> W·Σ_u p(v,u)·V x_u, where p(v,u) is proportional to exp⟨Q x_v, K x_u⟩ and W, V, Q, K are matrices of parameters.

Each layer has several heads side by side with separate matrices. That is why one can ask whether different heads do different jobs.

![One attention head as a weighted average; four heads side by side](../figures/attention_head.svg)

**4. To find out what a part does, switch it off.** Replace its output by its average, so it no longer says anything about the particular
surface, and see which answers break. As a control, do the same to random parts of equal size.

![Switching off one head and seeing which Betti number breaks](../figures/switching_off.svg)

**5. Networks cheat if they can.** If the number of vertices, edges and triangles is enough to guess the answer, a network learns to count
and no topology. So the tests here use look-alikes: complexes with equal counts and different homology.

![A hexagon and two triangles have equal counts and different homology](../figures/same_counts.svg)

| word | meaning here |
|---|---|
| parameter, weight | one adjustable number |
| training step | one nudge of all the parameters, after looking at a small batch of examples |
| from scratch, seed | starting from random parameters; the seed says which random ones, so two seeds are two independent attempts |
| frozen | not adjusted any more |
| fine-tuning | training a bit more, starting from an already trained network |
| validation, test set | examples never used for training; "matched" means built from look-alikes |
| baseline | what a simple method scores, for comparison |
| width, depth | length of the vectors; number of layers |
| probe, readout | a simple linear map used to check whether a fact can be read off a vector |
| ablation | switching a part off: its output is replaced by its average over many examples, so it says nothing about this one |
| mask | a list saying which parts stay on |

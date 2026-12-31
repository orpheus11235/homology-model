# Crash course: the machine learning in this project

For a reader who knows topology, has seen the 3Blue1Brown videos on neural networks, and knows two things about the subject: what a perceptron is, and that
gradient descent with backpropagation trains it. Everything else used here is built up from there, in order.

Every lesson ends with a question or two. Try them before opening the answer; they are the quickest way to find out what did not stick.

| lesson | what you can read afterwards |
|---|---|
| [1. A network is a point in a space of maps](#1-a-network-is-a-point-in-a-space-of-maps) | |
| [2. How a network gives an answer, and how wrong it is](#2-how-a-network-gives-an-answer-and-how-wrong-it-is) | |
| [3. What happens during training](#3-what-happens-during-training) | training logs |
| [4. When to believe a score](#4-when-to-believe-a-score) | every results table |
| [5. Feeding a graph to a network](#5-feeding-a-graph-to-a-network) | `before_morse/README.md` |
| [6. Attention and transformers](#6-attention-and-transformers) | `before_morse/RESULTS.md` |
| [7. The module G, number by number](#7-the-module-g-number-by-number) | `morse_model/morse_net.py` |
| [8. Building a network from modules](#8-building-a-network-from-modules) | `morse_homology/RESULTS.md`, sections 4, 5, 11, 12 |
| [9. Learning a choice instead of a number](#9-learning-a-choice-instead-of-a-number) | sections 6, 7 |
| [10. Looking inside a trained network](#10-looking-inside-a-trained-network) | sections 8 to 10 |
| [11. The whole story in the new words](#11-the-whole-story-in-the-new-words) | everything |

**The running example.** Take a hexagon, and two separate triangles. Both have 6 vertices and 6 edges, and every vertex has degree 2. But the hexagon has
(rank H_0, rank H_1) = (1, 1) and the triangles have (2, 2). How could a pile of multiplications and additions tell them apart?

![A hexagon and two triangles have equal counts and different homology](../figures/same_counts.svg)

---

## 1. A network is a point in a space of maps

A perceptron takes numbers in, multiplies them by weights, adds a bias, and applies a simple bend such as "replace negative numbers by 0". A network stacks
many of these. For our purposes, forget the neurons for a moment and think of the whole thing as

$$ f_\theta : X \to Y, \qquad \theta \in \mathbb{R}^N. $$

- $\theta$ is the list of all weights and biases, called the **parameters**. Our small module G has $N = 23{,}056$. The larger transformers here have about 900,000.
- The **architecture** is the formula with the $\theta$ left open: a map from $\mathbb{R}^N$ to the space of maps $X \to Y$. A person chooses it.
- **Training** picks the point $\theta$. A computer does that.

So "what did the person build in, and what did the training find?" has a precise meaning: architecture against $\theta$. Most of this project is about moving that line.

The bends matter. Without them, a stack of linear maps is one linear map, however deep. The bend used here is called GELU, a smoothed version of "replace negatives by 0".

<details><summary><b>Check:</b> two networks have the same architecture and different parameters. Can they compute the same map?</summary>

Yes. Permute the neurons of a hidden layer together with their weights, and the map is unchanged. So the map from parameters to functions is far from injective.
This is one reason why we cannot compare two trained networks weight by weight, and need the tools of lesson 10.
</details>

---

## 2. How a network gives an answer, and how wrong it is

The answer we want is a whole number, such as "2 components". Networks produce real numbers. The standard bridge has two steps.

**Scores to probabilities.** The network outputs one raw score per possible answer. Then **softmax** turns the scores $z_0, z_1, \dots$ into probabilities:

$$ p_i = \frac{e^{z_i}}{\sum_j e^{z_j}} $$

It is a smooth map from $\mathbb{R}^n$ onto the open simplex $\Delta^{n-1}$. The vertices of the simplex are the "completely certain" answers; the barycentre is "no idea".

![Raw scores become probabilities, and the largest one is the answer](../figures/softmax_answer.svg)

**Probabilities to a loss.** The **loss** is one number saying how wrong the network was. We use the *cross-entropy*:

$$ \text{loss} = -\log(\text{probability given to the true answer}). $$

| probability given to the truth | loss |
|---|---|
| 0.99997 | 0.00003 |
| 0.5 | 0.69 |
| 1/11, a blind guess among 11 answers | 2.4 |
| 0.01 | 4.6 |

Being confidently wrong is punished hardest. Several questions at once (H_0, H_1, H_2) means adding their losses. (In the networks built from modules, H_1 comes out of a formula as a real number, such as 1.97. There the loss is simply how far it is from the truth.)

**Accuracy** is different: the share of examples where the largest probability is on the truth. Accuracy jumps, the loss moves smoothly. We train on the loss and report the accuracy.

<details><summary><b>Check:</b> can the loss go down while the accuracy stays the same?</summary>

Yes. If the truth gets 0.6 instead of 0.51, the answer was already right, but the loss improved. The reverse surprise also happens: a few very confident mistakes can raise the loss while accuracy improves.
</details>

---

## 3. What happens during training

With the examples fixed, the loss is a function on parameter space, $L: \mathbb{R}^N \to \mathbb{R}$. Training follows its negative gradient downhill, in small
steps. (Yes, that is the flow from Morse theory, on the space of networks. Do not confuse it with the height function on our surfaces, which is a separate thing.)

![Training loop: surface to network to guess, compare with the true answer, nudge the numbers](../figures/training.svg)

The words you will meet:

- **Batch.** Using every example for every step is slow. Each step looks at a random handful, here usually 64, and follows the gradient of their average loss. So the path downhill is noisy.
- **Step.** One nudge of all parameters. Our runs take thousands: 8,000 for most, 250,000 for the longest.
- **Learning rate.** How far each nudge goes. Too large and it jumps around, too small and it never arrives. Ours rises at the start and shrinks to almost zero at the end, so a flat curve at the very end may only mean that the steps became tiny.
- **Optimizer.** The exact recipe for the nudge. We use AdamW, which keeps a running average of past gradients and scales the step separately for every parameter.
- **Seed.** The number that fixes all random choices: starting parameters and order of examples. Two seeds are two independent attempts, which may end in different valleys. "4 of 5 seeds" means 4 of 5 attempts.
- **Backpropagation.** The chain rule, organized so that one backward pass gives all $N$ derivatives. It needs every step from input to loss to have a useful derivative. Remember this for lesson 8.

**Where you start matters.** Our clearest example: G has 37 possible answers for the rank of H_1. With random parameters it gives each about 1/37, so "there is no loop" gets almost nothing, and *every* vertex of a surface looks like a maximum.
Training from there usually got stuck. Setting two numbers so that G starts out saying "one component, no loops" made a large difference. That is what the results call the **new start**.

<details><summary><b>Check:</b> one run fails and another, identical except for the seed, succeeds. What have you learned about the architecture?</summary>

That it <i>can</i> represent a solution and that training finds it only sometimes. A failure alone would not show that a solution does not exist. This is why we never judge a design from one run, and why the results keep saying "5 seeds".
</details>

---

## 4. When to believe a score

A network does whatever lowers the loss, and that need not be topology. Four habits protect us.

**Hold examples back.** With enough parameters a network can memorize. So it is judged on a **test set** it never trained on. (**Validation** examples are also held back, but we may look at them along the way.) Good on training examples and bad on test examples is called *overfitting*.

**Know what a cheap trick scores.** This is a **baseline**. If I only tell you the numbers of vertices, edges and triangles, you can often guess the homology. Our baseline does exactly that with a lookup table.

**Use look-alikes.** Better, take the trick away. In a **count-matched** test set, every surface comes with others that have equal counts and different answers. There, counting scores 46.1% (43.5% in the version with graphs). So 46% on such a test means "learned nothing but counting", even if it sounds respectable.

**Try something bigger.** Train on 14 to 24 vertices, test on 41 to 60. A network that found the real method should still work; one that found a method for small surfaces should break. This is the most revealing test in the project:

![Accuracy of each approach at the usual size and on larger surfaces](../figures/scoreboard.svg)

<details><summary><b>Check:</b> a network scores 98% on the matched test and 65% on larger surfaces. Memorizing, counting, or something else?</summary>

Something else. Memorizing would fail on the matched test, and counting would score about 44% there. It has learned a method that really separates look-alikes, but the method depends on size. This is what our best plain transformers do (lesson 11).
</details>

---

## 5. Feeding a graph to a network

A perceptron eats a fixed list of numbers. A graph is not a list. What should we do?

**First idea: flatten the adjacency matrix.** For 6 vertices, that is 36 numbers. It works badly. Renumber the vertices and the list changes completely, although the graph is the same. The network would have to learn each of the $6! = 720$ numberings.

**Better: treat it as a set of vertices.** Give every vertex its own vector, called a **token**, and use the *same* map on every token. Using one set of parameters in many places is **weight sharing**, and it is the most important trick in the field. Two kinds of steps keep everything symmetric:

- *equivariant* steps: permute the tokens and the results are permuted the same way;
- one *invariant* step at the end: add all the vectors up. (This is called **pooling**.)

A composite of equivariant maps followed by an invariant one is invariant. You knew that already.

**What does a vertex know at the start?** Its token begins with two pieces of information: which slot it sits in, and its row of the adjacency matrix.

```
slots:        0 1 2 3 4 5       0 1 2 3 4 5
vertex 1  →   0 1 0 0 0 0   |   1 0 1 0 0 0       "I am in slot 1; my neighbours are in slots 0 and 2"
```

**Why the slot?** In the running example every vertex has degree 2 and so do all its neighbours. If vertices were anonymous, a vertex of the hexagon could never find out that it is not in a triangle by comparing notes with its neighbours: everything it hears is the same.
Names break the tie. "The neighbour of my neighbour is my other neighbour" can only be said with names.

The price: the names are arbitrary, so the network has to learn that they do not matter. We draw new random slots all the time, so that no particular naming is worth remembering.

(In `before_morse` the tokens are the maximal simplices instead of the vertices, each written as a 0/1 row saying which vertices it contains. And instead of a sum at the end, the answer is read from one extra token that listens to all the others. It is invariant for the same reason.)

![A complex is written as one 0/1 row per maximal simplex](../figures/complex_to_rows.svg)

<details><summary><b>Check:</b> the network is exactly invariant under one group action and only approximately, by learning, under another. Which are they?</summary>

Exactly: reordering the list of tokens, because every step treats them alike and the end is a sum. By learning only: renaming the vertices, which also permutes the entries <i>inside</i> each row. The architecture does nothing about that.
</details>

---

## 6. Attention and transformers

The tokens now have to talk, since no vertex can see the number of components alone. **Attention** is how. We get there by changing one thing in the network you already know.

### First, what does not change

Two things are easy to mix up:

- the **architecture**: the formula that turns an input into an answer. A stack of perceptron layers is one. A transformer is another.
- the **training method**: how the parameters in the formula are found. That is gradient descent, with backpropagation computing the slopes.

**A transformer is trained by exactly the same backpropagation as a perceptron network.** Nothing in lesson 3 changes. Only the formula is new, so the thing to compare attention with is an *ordinary layer*.

### An ordinary layer: the weights are fixed

One neuron of an ordinary layer takes a weighted sum of its inputs (then adds a bias and bends):

$$ y = w_1 x_1 + w_2 x_2 + w_3 x_3 . $$

Training chooses $w_1, w_2, w_3$. After that they are frozen, and *every* input meets the same weights. Say $w = (0.8,\ 0.1,\ 0.1)$. This neuron listens mainly to place 1, always.

That is fine if place 1 always means the same thing, such as one pixel of an image. For a graph it is bad. In one graph the vertex worth hearing (say, my neighbour) sits in place 1, in the next graph in place 3. A fixed $w$ cannot follow it.

### Attention: the weights are computed from the input

Attention keeps the weighted sum and changes where the weights come from:

$$ y = p_1 x_1 + p_2 x_2 + p_3 x_3, \qquad p = \text{a function of the input itself}. $$

If the neighbour sits in place 1, the weights come out as $(0.79,\ 0.11,\ 0.11)$. If it sits in place 3, they come out as $(0.11,\ 0.11,\ 0.79)$. Same parameters, different weights.

![An ordinary layer uses the same weights for every input; attention computes new ones each time](../figures/fixed_or_computed.svg)

So what does training choose, if not the weights? It chooses the **rule** that computes them: "listen to whoever looks like this".

| | ordinary layer | attention |
|---|---|---|
| what it computes | a weighted sum | a weighted sum |
| the weights are | parameters | computed afresh for each input |
| training finds | the weights | the rule that computes the weights (and what gets sent) |
| if the vertices are listed in another order | the result changes | the results are only reordered with them |
| if there are more vertices | it needs more weights | the same rule still applies |
| trained by | gradient descent and backpropagation | the same |

If you like: an ordinary layer is linear in $x$ before the bend. Attention multiplies inputs by each other. Without the softmax below it would be cubic: $x$ appears twice in the weights (who asks, who answers) and once in what is summed. The softmax then turns the weights into a true average.

### One head: the rule itself

What rule turns the input into weights? The simplest useful one: give every pair of vertices a score with an inner product, then turn the scores into percentages.
Each vertex $v$ has a vector $x_v$. An attention **head** does this:

1. $v$ forms a *query* $Q x_v$: what am I looking for?
2. every vertex $u$ forms a *key* $K x_u$: what do I have to offer?
3. the match is the inner product $\langle Q x_v, K x_u \rangle$. Softmax over $u$ turns the matches into percentages $p(v,u)$ that add up to 1;
4. every $u$ sends a *message* $V x_u$, and $v$ receives the average $\sum_u p(v,u)\, V x_u$.

Steps 1 to 3 compute the weights. Step 4 is the weighted sum. $Q$, $K$ and $V$ are matrices of parameters, the same for all vertices, and they are what backpropagation adjusts. The percentages $p(v,u)$ are *not* parameters: they are recomputed for every graph. (The matches are also divided by a constant to keep them moderate.)

![One attention head as a weighted average; four heads side by side](../figures/attention_head.svg)

**By hand.** Vertex $v$ matches $a, b, c$ with scores $2, 0, 0$. Since $e^2 \approx 7.4$ and $e^0 = 1$, the percentages are $7.4/9.4$, $1/9.4$, $1/9.4$, or 79%, 11%, 11%. So $v$ mostly hears $a$. (These are the weights of the example above.)

**The way to think about it.** $p$ is a weighted graph on the vertices, *computed from the data*. The given graph says who is adjacent. The head decides who should listen to whom, and it may choose neighbours, or non-neighbours, or something with no name.

### Several heads, several layers

A layer has several heads side by side, each with its own $Q, K, V$, so that $v$ can ask four different questions at once. Afterwards each token passes alone through a small network, the **neurons** (3Blue1Brown calls this the multilayer perceptron).

**Careful: this is not the ordinary layer from the start of the lesson.** That one took all the vertices as input at once. The neurons are a small perceptron network $f$ that takes the vector of *one* vertex. It is run once per vertex, with the same parameters every time:

$$ (x_1, \dots, x_{10}) \mapsto (f(x_1), \dots, f(x_{10})). $$

With 10 vertices and 32 numbers each, an ordinary layer on everything would be a full $320 \times 320$ matrix. Each linear map inside $f$, seen as a matrix on everything, is block diagonal with one block $W$ repeated: $I_{10} \otimes W$. The zeros off the diagonal
mean that nothing moves between vertices. The designer chose this. It keeps the symmetry, works for any number of vertices, and needs far fewer parameters.

After attention, $x_3$ already contains what vertex 3 has heard. So $f$ can work with news from other vertices, but it cannot fetch any. In short: *attention moves information between vertices, neurons process it within one vertex.*

Attention followed by neurons is one **layer**. Repeating a layer means repeating its *design*: each layer has its own parameters, which start out random and become different in training. (Within one layer, all vertices do share the same parameters.) A **transformer** is an embedding (a linear map making the first vectors), several layers, a sum, and a last small network that produces the scores.

![A transformer: tokens, attention, neurons, repeated six times, then a sum](../figures/transformer.svg)

Two technical details, so that the code does not surprise you:

- **Residual connection.** Each step *adds* to the vector instead of replacing it: $x \leftarrow x + \text{attention}(x)$, then $x \leftarrow x + \text{neurons}(x)$. So the vector is a notepad on which every part writes, and early notes stay readable.
- **Layer normalization.** Before each step a vector is shifted and rescaled to a standard size. It keeps numbers from exploding and does nothing clever.

### Why depth matters

Suppose every vertex knows its neighbours. After asking *them* what they know, it knows everything within 2 steps. Ask again, and it is 4, then 8.

![How far a vertex can see along a path after each layer](../figures/layers_double_reach.svg)

So a path of length 8 can be settled in 3 layers. This is the best case in an idealized picture. Whether a trained network works this way has to be checked. But it explains why larger surfaces are harder, and why the number of layers matters.

<details><summary><b>Check:</b> after training, we show the network two different graphs. Which of these are the same for both: Q, K, V, the percentages p(v,u), the weights of the neurons?</summary>

All except the percentages. Q, K, V and the neurons' weights are parameters, fixed once training ends. The percentages are computed again for each graph.
</details>

<details><summary><b>Check:</b> how could two layers tell the hexagon from the two triangles?</summary>

One possible way. First layer: every vertex listens to its neighbours and collects the slots they know, which are the slots within 2 steps. In a triangle that is 3 slots; in the hexagon it is 5. Now the vertices are no longer all alike.
The network can turn "my piece has 3 vertices" into the number 1/3 at each vertex. The final sum is then 6 · 1/3 = 2 components. This is not just a story: our large transformers carry a signal close to 1/(size of my piece) at each vertex, and nobody told them to (lesson 10).
</details>

<details><summary><b>Check:</b> which of these moves information between vertices: embedding, attention, neurons, sum?</summary>

Attention, and the sum at the very end. The other two act on each token alone.
</details>

---

## 7. The module G, number by number

G is a complete transformer, small enough to write down. **Input:** a graph with at most 10 vertices. **Output:** scores for the rank of H_0 (0 to 10) and of H_1 (0 to 36).

![What G does, and the steps inside it for one graph](../figures/inside_g.svg)

The same steps with their sizes:

| step | what happens | parameters |
|---|---|---|
| input | 10 slots; each vertex has 10 numbers for its slot and 10 for its neighbours | |
| embedding | 20 numbers → a vector of 32 | 20·32 + 32 = 672 |
| layer 1 | attention with 4 heads, then neurons 32 → 64 → 32 | 8,544 |
| layer 2 | the same shape, with its own parameters | 8,544 |
| normalize, sum | 10 vectors → 1 vector of 32; empty slots do not count | 64 |
| final small network | 32 → 64 → 48 scores, which is 11 + 37 | 5,232 |
| **total** | | **23,056** |

"Width 32, 2 layers" is the usual way to say all this in short.

**The sum step.** After layer 2 there is one vector per vertex, but we want one answer for the whole graph. So the vectors are added, entry by entry (numbers invented):

```
vertex 1:  ( 0.3,  1.2, ... )
vertex 2:  ( 0.5, -0.2, ... )
vertex 3:  ( 0.2,  0.4, ... )
           ------------------
sum:       ( 1.0,  1.4, ... )     32 numbers describing the whole graph
```

The final small network sees only this one vector. The order of the vertices does not matter, and any number of vertices gives 32 numbers. The layers before can prepare the vectors so that the sum means something: if one entry of each vector is 1/(size of my component), then that
entry of the sum is the number of components. (An illustration; we have not checked that G does it this way.) The 64 parameters belong to the normalizing, which rescales each vector before the sum. Adding needs none.

**Something to notice in the picture.** After layer 1, vertices 0, 1 and 2 have nearly the same vector, and 3 and 4 have different ones: the triangle has become recognizable as a group. This is a tendency, not a rule. In 3,000 random graphs, two vertices of the same piece are closer to each other than two from different pieces about 82% of the time, against 29% in an untrained G (chance is 50%; `experiments/g_pieces_check.py`).
We have not tested whether G uses this to count.

Its training is the plainest there is: random graphs, exact answers from linear algebra, cross-entropy, a few thousand steps. It then gets both ranks right on 99.6% of graphs it has not seen.

**Ask it something yourself.** From the folder `morse_homology`:

```bash
../.venv315/bin/python try_g.py "0-1 1-2 2-0  3-4 4-5 5-3"     # two triangles
../.venv315/bin/python try_g.py "0-1 1-2 2-3 3-4 4-5 5-0"      # a hexagon
```

**A flaw that only a topologist would enjoy.** What does G say about the *empty graph*? The sum over no vertices is the zero vector, whatever the parameters in the layers are. So the answer for the empty graph depends only on the final small network, which also has to serve every other graph.
Taught directly, G manages. Taught indirectly, as part of a larger network, it could hardly learn this at all, and the empty graph is exactly what a minimum looks like from below. That spoiled a whole round of 20 runs before we noticed (`RESULTS.md`, section 11).

<details><summary><b>Check:</b> G has 10 slots. What happens with a graph on 11 vertices?</summary>

It cannot be entered at all. This is a real limit of the design: some large surfaces have more than 10 minima, or a vertex with more than 10 lower neighbours, and had to be left out.
</details>

---

## 8. Building a network from modules

Now put copies of G together. The surface is cut into small graphs, G answers questions about them, the answers form two new graphs, and G is asked about those.

![Surface to G to critical points to two graphs to G to H_0 and H_2, then H_1 from the Euler characteristic](../figures/assembled_network.svg)

**How does a surface get into G?** It never does as a whole: G takes only small graphs. It is asked one question *per vertex*. For a vertex $v$, take the neighbours that lie below $v$, and join two of them if they form a triangle with $v$. This small graph is the **lower link**, what $v$ sees when it looks down.
So the first "G" in the picture is G run once for every vertex. Its two numbers say what kind of point $v$ is.

**A worked example.** A torus with 36 vertices: glue the left side of the grid to the right and the top to the bottom. No two critical points are neighbours, so one has to walk to get from one to another. In the lower links, the grey number in the middle is the vertex itself; it is not part of the link.

![All uses of G on a torus with 36 vertices](../figures/assembled_expanded.svg)

Follow one saddle: from 17, the two pieces of the lower link start two walks down, 17 → 7 → 5 → 3 → 1 (leaving at the top and coming back at the bottom) and 17 → 6 → 0. So 17 joins the minima 0 and 1.

G does the same thing all 38 times: it takes a graph and returns the number of pieces and of loops. It does not know what a saddle is. *We* read "2 pieces" as "saddle" in step 1 and "1 piece" as "H_0 = 1" in step 2.
Beware of the double meaning of H_0: G computes the H_0 of a *small graph*, and from several of those we get the H_0 of the *surface*.

- **Why χ adds up like that:** adding vertex $v$ glues a cone onto its lower link, which changes the Euler characteristic by 1 − pieces + loops.
- **Why H_2 is a question about pieces:** every closed component of the surface contributes exactly 1 to H_2 (mod 2), and components can be counted from the maxima as well as from the minima. With a boundary, we close it with a cone first and subtract 1 at the end.
- Cutting out the links, walking, and the arithmetic are fixed code. Only G is learned.

The whole is again a map $f_\theta$, so everything from lessons 1 to 4 applies. Three new questions come up.

### What do modules say to each other?

**Short answer: probabilities, all the way through. Rounding happens only at the very end.** The boxes in the diagrams say "critical points" and "minima", but no decision is made there. What flows along the arrows is numbers between 0 and 1:

| what is passed on | how it is computed |
|---|---|
| how much $v$ is a minimum | G's probability that the lower link of $v$ has 0 pieces |
| how much $v$ is a saddle | G's probability of 2 or more pieces |
| how much $v$ is a maximum | G's probability of at least one loop |
| the graph of minima | each vertex is present as much as it is a minimum; an edge is as strong as the probability that at least one saddle joins its two ends |
| χ | adds up G's *average* ranks: 90% "1 piece" and 10% "2 pieces" counts as 1.1 pieces |
| the final answers | H_0 and H_2: the most likely number. H_1: rounded to the nearest whole number |

So in the second step G receives graphs with fractional vertices and edges. The three numbers for one vertex need not add up to 1: a badly trained G can call it both a saddle and a maximum. The walks up and down are true yes/no steps, but they depend only on the heights, not on G.

**Why not decide at once?** "Vertex 5 is a minimum: yes." That is clear, but it has no slope. Nudge a parameter and the answer stays "yes", so the derivative is zero and backpropagation has nothing to pass on. So during training, a module says "minimum with probability 0.93".

![A yes/no answer has no slope to follow; a probability does](../figures/slopes.svg)

This has a side effect. A probability is a real number, and the next module can read more into it than was meant: "0.24 means minimum, 0.07 means not". We call this a **private code**. The final answers are right, but the parts do not play the roles we gave them.
To detect it, we round the messages to yes/no after training and see whether the network still works. In the tables this is "with yes/no answers", or "hard" in the code ("soft" means with probabilities). The pre-trained G is already almost certain of everything, so rounding changes nothing (99.97% and 100%). Networks whose parts were trained from the final answers alone can fall from 99.9% to 3-56%.

### Who gets trained, and on what?

| word | meaning |
|---|---|
| **pre-trained** | G first learned its own small task (graphs) and was then plugged in |
| **frozen** | plugged in and never changed again |
| **fine-tuned** | plugged in, then the whole network was trained a little more on surfaces |
| **from scratch** | nothing was trained before; all parts start random and learn from the final answers alone |

Note how little information "from scratch" gets: three numbers per surface, and no word about minima or saddles. The blame for a wrong answer reaches the parts only through the chain rule.

### Same module or separate modules?

![Three separate modules against one module used in three places](../figures/sharing.svg)

With **shared weights**, the gradients from the three places are added, since $\theta$ appears three times in the formula. That can help, because practice in one place benefits the others. It can also hurt, and we saw exactly how: as a piece-counter G only ever met answers from 1 to 3, so it learned never to say more. As a detector it sometimes needed 4.
One operation at every vertex of the tree has to suit all of its uses at once. When we trained on surfaces with more pieces, both uses covered the same range, and sharing worked in 4 of 5 attempts.

<details><summary><b>Check:</b> a network is 100% right with probabilities and 5% right with yes/no answers. What does that tell you?</summary>

It solves the task, but not with the roles we designed. The numbers passed between its parts carry a private code that rounding destroys. (It can also be harmless: one of our runs had every role right and only wrote "maximum" in an odd way, which upset the exact count for H_1.)
</details>

---

## 9. Learning a choice instead of a number

Some decisions have no in-between: *should G look at the lower neighbours or the upper ones?* There is no slope between two plugs, so gradient descent does not apply directly.

The way out is to make the *probability* of each choice the parameter, and learn by trial and error:

1. give every option a probability, at first all equal;
2. draw a complete wiring at random, build it, and test it on a few surfaces;
3. if it did better than the average of the others, raise the probability of every choice it made; if worse, lower it;
4. repeat.

![Choose from the menu, build, test, score, and make good choices more likely](../figures/learned_wiring.svg)

This is **REINFORCE**, the simplest kind of *reinforcement learning*. As a formula, for a choice $c$ made with probability $\pi(c)$, move the parameters along

$$ (\text{score} - \text{average score}) \cdot \nabla \log \pi(c), $$

which on average is the gradient of the expected score. (We usually also add a small reward for staying undecided, so that it does not settle too early.)

It is much noisier than ordinary gradient descent. A good choice inside a bad wiring gets punished along with it, and early luck can lock in a mistake. That is why learning H_0 and H_2 first, and H_1 afterwards, worked better than learning all three at once (85% against 54%).

<details><summary><b>Check:</b> why subtract the average score?</summary>

Otherwise every wiring with a positive score would be encouraged, bad ones included. Only the comparison carries information. Subtracting a constant does not change the average direction, since probabilities add up to 1 and so their gradients add up to 0, but it removes a lot of noise.
</details>

---

## 10. Looking inside a trained network

After training we have 900,000 numbers that work. Do they contain anything like our modules? This is called **interpretability**. Each tool answers a different question.

| tool | what we do | what it can show |
|---|---|---|
| **ablation** | replace one part's output by its average | whether the network *needs* that part |
| **probe** | fit a linear map from the vectors to a fact, such as the size of my piece | whether the fact *can be read off* |
| **steering** | push the vectors along a direction and watch the answer | whether the network *uses* that direction |
| **mask** | search for the smallest set of parts that still gives one answer | which parts are *enough* for it |

![Switching off one head and seeing which Betti number breaks](../figures/switching_off.svg)

**Ablation in detail: the average of what?** A head produces a vector of 32 numbers for each vertex of each surface. These vectors change with the input, and that is how the head tells the rest of the network anything. We run 1,500 training surfaces, collect this head's vectors for all their vertices, and average them into *one fixed vector*.
Then we test on other surfaces, and whenever the head would speak, we insert the fixed vector instead. Every vertex of every surface now hears the same thing from it, so it says nothing about the input. The rest runs as usual, and nothing is retrained. If the answers stay right, the network did not need that information.
It is like jamming a thermometer at the yearly average, and seeing whether any decision gets worse.

Two real heads from our first transformer (surfaces with boundary):

| | H_0 | H_1 | H_2 |
|---|---|---|---|
| nothing removed | 99.5% | 98.8% | 99.9% |
| a third-layer head replaced by its average | 99.7% | 98.8% | 99.8% |
| a second-layer head replaced by its average | 98.1% | **69.8%** | 98.2% |

*Why not zero?* The later parts expect something typical from that head. Zero may be a value they never met, and then things break because the input is strange, not because information is missing.
*What it cannot tell:* a part that is not needed may still do something that another part also does. And "needed" does not say what for.

"Can be read off" and "is used" are different, and confusing them is the classic mistake. The room temperature can be read off a thermometer; that does not mean the heating looks at it.

**Every claim needs a control.** Break any part and something gets worse. So we also break random parts of the same size, probe an *untrained* network, and push in random directions. Only the difference counts.

**And it needs repeats.** In two networks we found one attention head that mattered almost only for H_1. We predicted, in writing, that two new networks would have one too. One did, and one did not. Without the second pair we would have reported something false.

What did turn up in all four networks: every vertex carries roughly 1/(size of its piece). Added up over the vertices, that is the number of pieces.

**What "carries" means.** There is one direction $w$ and one constant $b$, the same for all vertices and all surfaces, with $\langle w, x_v \rangle + b \approx 1/(\text{size of the piece of } v)$. No single entry of the vector is this number; it is spread over many entries. We found $w$ by fitting it (a probe): by the third layer it explains 84-87% of the variation, against about 0% in an untrained network.
Because the formula is linear, it survives the final sum of the vectors, and that is where the count of pieces appears.

**Is it used?** Partly. Pushing the vectors along this direction by "two more pieces" raises H_0 by exactly one in 58-75% of cases, against 0-2% for control directions. But a push of "one more piece" does so in only 11-46%. So it is part of how these networks count, not all of it.

**H_1 and H_2 too.** Each vertex also carries a share of the other two: (Betti number of its piece)/(size of its piece). By the third layer a linear formula explains 85-90% of the variation for H_2 and 73-80% for H_1, and nothing in an untrained network. Pushing the H_2 share raises H_2, and only H_2, in 33-58% of cases, against at most 1% for random directions, so it is used. Pushing the H_1 share raises H_1 in 27-44%, but so does pushing "number of neighbours", which points in nearly the same direction. So for H_1 we cannot tell which of the two the network reads.

![Each vertex carries one over the size of its piece; the sum is the number of pieces](../figures/one_over_size.svg)

<details><summary><b>Check:</b> a probe reads "size of my piece" perfectly from the vectors of a trained network. What two things should you ask before getting excited?</summary>

Does it also work on an untrained network? If so, the fact was already in the input. And does changing that signal change the answer? If not, it is there but not used.
</details>

---

## 11. The whole story in the new words

You can now read this without a translator.

1. **Modules work.** Pre-train G on small random graphs, freeze it, use it three times with fixed wiring: 99.97% on the count-matched test, never having seen a surface.
2. **The wiring can partly be learned**, by trial and error from a menu, with G frozen: 85% on average when learned in stages.
3. **A plain transformer can do it too**, from scratch, with nothing built in: 98% once boundary edges are marked in the input. But it drops to 60-65% on larger surfaces.
4. **Inside it are no modules like ours.** Ablations find heads that all three answers need, in most copies one head mainly for H_1, and in all copies the 1/(size of piece) signal.
5. **Fixed wiring, blank parts, without the one fact of point 6: failure.** 1 run in 40 solves the task. (Half of the 40 already had the sensible start. In the fair comparison with point 6, it is 1 run in 5.)
6. **Fixed wiring, blank parts, a sensible start and one fact about the empty graph: success.** 10 of 10 runs with separate modules. In half of them the parts take up the roles we designed.
7. **One shared module works too**, if its different uses need the same range of answers.
8. **Blank parts that may choose which module goes where: success.** Even without any pressure, 17 of 20 runs gave the two counting jobs the same module and finding critical points its own. A price on extra modules pushes this further: one module was used everywhere in 3 of 20 runs without a price, 13 of 20 with a small one and 20 of 20 with a larger one. It also makes training less reliable: 20, 17 and 12 of 20 solve the task.
9. **Blank parts and blank wiring together: failure, in an interesting way.** 0 of 5. All five find the same correct shortcut for H_2, but it spoils the detector for H_1.

![Two correct ways to H_2, and what each leaves for H_1](../figures/shortcut.svg)

![Accuracy of every run, by what it was given](../figures/one_fact_runs.svg)

**Two hypotheses.** *A network can be trained in modules:* yes, by points 1, 7 and 8. *Modules arise by themselves:* not in a plain transformer (4), but the parts can form by themselves once the wiring is given (6), and networks then often choose to reuse one (8). The whole wiring did not arise together with the parts (9). Everything here is one task and small networks.

**What to read next**

1. [morse_homology/README.md](../morse_homology/README.md): the topology, and the findings in one page.
2. [morse_homology/RESULTS.md](../morse_homology/RESULTS.md): sections 4 and 11 to 13 first, since they belong together. Then 8 to 10 for the plain transformer. Sections 5 to 7 can wait.
3. [morse_homology/HYPOTHESES.md](../morse_homology/HYPOTHESES.md): what we predicted and how often we were wrong.
4. `morse_homology/morse_model/morse_net.py`: about 200 lines. `Block` is lesson 6, `GraphRank` is lesson 7, `MorseNet` is lesson 8.

If you want one more video, 3Blue1Brown's chapters on attention and on transformers fit between lessons 5 and 7. They use words where we use vertices; nothing else changes.

There is a short word list at the end of the [five pictures](FIVE_PICTURES.md#machine-learning-in-five-pictures).

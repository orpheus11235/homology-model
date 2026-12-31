# Fumbling Around with Interpretability

*tl;dr neural networks don't spontaneously organize into your favorite way to solve a problem but they definitely do... something.*

This repo is a summary of a little self-guided[^role] learning/experimentation that I did while trying to get a bit of a handle on neural network modularity (with an eye towards interpretability). I will be informal, omit discussing most of the method, and cherry pick just the more interesting experiments. Even then, the intention is not really for this intro to be read all the way through: the correct way to read this doc is to read until you think "I bet I could do a similar type of experimentation with X problem." Then, stop reading and do that.

<!-- Background I'm starting with: a PhD in math, a bunch of blog posts, and the 3B1B videos about neural net architecture. -->

I have some high-level views about how machine learning works, but I understand ML in a similar way to how someone who knows the phrase *"the homotopy theory of spaces is the free cocomplete (∞,1)-category on a single object"* understands the homotopy groups of spheres. 

In other words, I don't understand ML. 

Now, every time I say to myself "ah yes, of course I understand [X concept in math] that's just a special case of [Y construction in (higher) category theory]," I point myself to the following quote I keep posted near my desk:

> "To speak informatively about bakery you have got to have put your hands in the dough."[^diderot]

So this was essentially an attempt for me to put my hands in the dough. 

**METAGOAL:** understand anything (anything!) about interpretability. 

**MORE CONCRETE GOAL:** be able to point at some part of a small neural network and say "ah yes, those \_\_\_\_ parameters can simply be described as doing \_\_\_\_\_\_."

This "more concrete goal" is still a little vague, I suppose. I guess what I mean is I'd like to train a small neural network, and then be able to (essentially) decompose it into smaller pieces, and understand how those smaller pieces fit together. (Of course, I'm not assuming that I can actually understand how those little parts work---they can be little black boxes). 

My basic attitude was: "maybe if I train a neural network to solve a (highly modularizable) problem, it will modularize itself in order to solve the problem." For the problem I picked computing Betti numbers of surfaces (modeled by graphs).[^betti]

**Step 1:** Train neural networks to do all the subtasks involved in computing Betti numbers of a surface, and then "by hand" (i.e. with Claude's help) put them together into a big neural network that computes homology.

**Step 2:** Train a basic neural network independently to compute the Betti numbers of a surface.

**Step 3:** look at the neural network obtained from step 2, and try to look inside to see if we managed to spontaneously replicate the modular architecture of step 1.

**Step 4:** realize that we didn't even come close. Ask Claude to try a bunch of different ways to repeat step 2 in ways that will increase the probability step 3 works.

**Step 5:** ...

Okay, so I probably shouldn't have been surprised that a neural network trained from nothing didn't end up at the highly specific architecture made up in step 1, even if that did have a trained component. My expectations were clearly a little biased from reading too many blog articles about e.g. [finding irreducible group representations in the arithmetic calculations of LLMs](https://arxiv.org/abs/2302.03025). So, trying to get a more interesting result, I told Claude: "what if we tried \_\_\_\_\_" about a dozen times. I'll summarize the few that gave what seemed to be the most interesting results (where "most interesting" means "taught me the most"). But first, an overview of the problem and the solution I was hoping to converge to:

## MORSE HOMOLOGY AND THE GOAL ARCHITECTURE

So the thing we'll be training networks to do is compute the Betti numbers of a surface, modeled as a graph. It's not important to know what Betti numbers are or how this works (though there is a writeup in the notes). What made me want to try this is that the problem has a bit of a recursive structure, in which you can compute the Betti numbers of some 1-dimensional fragments of the surface and then assemble those together. Here's sort of the flow of the problem:

![Computing Betti numbers](figures/post_wiring.svg)

I'd already trained a neural network to do the 1-dimensional subtask part of this setup, the thing that you do in part D, and it did quite well. The other steps are all pretty simple, and unsurprisingly it wasn't too bad to train neural networks for all of those. Here are the stats on this composite network:

| box in the diagram | what its network does | parameters |
|---|---|---|
| **build lower links** | finds each point's lower neighbours and hands them to D | 100,482 |
| the three **D** boxes (one network) | the 1D subtask: H₀ and H₁ of a small graph (a larger D than in Experiment 2, for graphs of up to 16 vertices) | 65,980 |
| **label points** | names each point minimum, saddle or maximum, and works out χ | 6,339 |
| the two **build graph** boxes (one network) | follows steepest paths and joins minima (or maxima) through saddles | 259,370 |
| **compute H₁** | H₀ + H₂ − χ | 36 |
| **total** | | **432,207** |

| test surfaces | all three of H₀, H₁, H₂ right |
|---|---|
| 1,500 surfaces of 14–40 vertices | 96.9% |
| 1,500 larger surfaces of 41–60 vertices | 81.6% |

So this sort of "hand-wired" neural network solves the task well. It's also extremely understandable, modulo all the individual pieces being black boxes. There's a funny feeling to that: I don't understand what's happening in a single neuron, but feel like I "understand" the composite. 


## EXPERIMENT 1: ORDINARY TRANSFORMER

Like I said, what I was really hoping would happen is that I would train a model to solve the problem, then "open it up" and find the handwired setup above "hiding" inside of it. I'm not sure concretely what I was expecting, except that it would be something that could be represented like this: we train an ordinary transformer...

![A transformer](figures/post_transformer.svg)

...and when we "look inside," we see:

![The same transformer, see-through, over the handwired setup](figures/post_veneer.svg)

...(or something like that).

This didn't really happen at all. Firstly, giving it the data in the same format actually resulted in pretty poor performance:[^1]

| transformer, edges not marked | all three right (14–40 vertices) | on larger surfaces (41–60) |
|---|---|---|
| 900k parameters, short training | 58.5% | 9–11% |
| the same, trained much longer | 75.1% | 39.1% |
| *for comparison: guessing from vertex, edge and triangle counts* | *43.5%* | *34.0%* |

Claude suggested we might get better results if we prepare the data slightly differently by marking which edges of the graph are boundaries, which did get better (but still not as good) results: 

| on the same test, boundary edges marked | parameters | all three right (14–40 vertices) | on larger surfaces (41–60) |
|---|---|---|---|
| transformer, 6 layers, one token per vertex (5 runs) | about 900,000 | 97.8–98.3% | 60–67% |
| transformer, 12 layers, one token per vertex | 1,699,278 | 99.2% | 74.6% |
| transformer, 12 layers, one token per pair of vertices | 824,350 | 99.7% | 63.0% |
| *for comparison: the design above, built from transformer parts (each box taught its own answers)* | *432,207* | *96.9%* | *81.6%* |

Even once we had okayish performance, Claude didn't find anything like the sort of modular decomposition I was hoping for. However, it did find a much more basic interpretable thing: in this transformer, there is one token vector per vertex of the graph. Claude noticed that by the end, each token t<sup>v</sup> (where v is the vertex that the token was initialized as) carries the value 1/|K<sub>v</sub>|, where K<sub>v</sub> is the connected component that v is in.[^2] Claude also informed me that it could pinpoint (via "ablation," which as I understand it is a fancy word for "applying a projection matrix and seeing what breaks") that a particular piece of the transformer was doing the work of computing H₁, although it wasn't nearly so obvious *how* exactly it was doing it. 

## EXPERIMENT 2: WIRING GIVEN, 1D-SUBMODULES TRAINED

Okay, so it was probably a little silly to think a transformer was going to wire itself into exactly the same solution as mine (it would have been so cool, though!). But here's something that sounds a lot more reasonable: let's say I start with everything except the component that is meant to solve the 1D subtask trained. If we train this composite network to solve the big problem, will the submodules end up learning how to solve the 1D subtask? This is sort of like starting with a random seed that happens to be "architecturally close" to the one I'm hoping to stumble onto.

![The wiring is fixed and the three submodules are blank](figures/post_blank.svg)

After training this network (i.e. training the submodule D), the hope was that D would have become a solver for the 1D problem. First, here's how the overall network did solving the big problem:

| composite network with one shared D | runs solved | average score (surfaces of 14–24 vertices) |
|---|---|---|
| smaller D | 0 of 5 | 77.1% |
| larger D | 0 of 5 | 84.3% |
| smaller D, training surfaces with more pieces | 1 of 5 | 81.0% |
| larger D, training surfaces with more pieces | 4 of 5 | 95.1% |

Interestingly, we needed to use more complex training data here to have any success solving (here "solved" means at least 99% right). Now here's how well the submodule D did on its own, taken from the five runs that solved the big problem:

| run | size of D | composite network, on surfaces | D alone: H₀ right | D alone: H₁ right | D alone: both right |
|---|---|---|---|---|---|
| 1 | 23,088 parameters | 99.97% | 75% | 60% | 55% |
| 2 | 64,560 parameters | 99.97% | 76% | 57% | 49% |
| 3 | 64,560 parameters | 99.97% | 62% | 55% | 37% |
| 4 | 64,560 parameters | 99.93% | 49% | 59% | 33% |
| 5 | 64,560 parameters | 99.97% | 56% | 59% | 47% |

The last three columns are on random graphs. For comparison, the D trained directly on graphs had 23,056 parameters and gets both right on 99.6% of them. 

Okay, so it didn't really work. Retrospecting, though, this makes sense: you don't need the full power of computing graph Betti numbers (for arbitrary graphs) when doing the 1D subtask for this problem, so it's not really getting good training data here. There's also a bit of ML oversight here: the submodule could somehow be carrying the same information, just jumbled up a different way in the outputs (since it's trained in series with itself, it can jumble up the output as long as it also learns to jumble up the input). So to test this I tried to see if we could pull a graph-homology-computing neural network out of the trained submodules (by postcomposing with some function). More specifically I trained a very small network that took in the output of D and whose goal was to produce graph Betti numbers. So training the following setup:

![D is kept fixed and the small network after it is trained](figures/post_probe.svg)

This did not produce anything good.

| input to the small network | both counts right, on random graphs |
|---|---|
| the raw graph | 70% |
| output of an untrained D (random weights) | 72% |
| output of D (trained as a component of larger network) | 79% |

So pretty negligible gains from D---not exactly consistent with "D basically computes graph homology, up to some encoding."

## EXPERIMENT 3: WIRING GIVEN, SUBMODULES CHOSEN

Okay, so Experiment 1 was to see if a blank-slate architecture would magically find my specific way of solving the problem (it didn't). Experiment 2 was to see if it would find the same subtask solution when forced to decompose the problem the same way (meh).[^3] 
I also wanted to see if I could nudge it towards *wiring* itself similarly to my setup. For Experiment 3, I wanted to see if it would fall into a pattern of reusing some part. Here's the rough schema: we start with the same basic wiring setup, and 3 blank spots where that graph submodule went. However, this time we don't force the network to use the same part in all 3 spots: instead we try to let it choose whether or not to reuse parts. 

We have 3 different (initially untrained) submodules---call them X,Y,Z. Now, you act as though all 3 are possibilities for each of the three spots, initially with equal probabilities. You then start training: as in Experiment 2, everything but the 1D-task submodules stays fixed, while the submodules are the component being trained. But now, you're also training *the probabilities for each submodule to go in each spot* (i.e. we update the probabilities during training according to how well each submodule does in each slot). So X,Y,Z each start off being trained to go in all spots, but as training continues the probabilities (hopefully) tend towards 0's and 1's, modeling each spot "selecting" a submodule.

![Experiment 3: each of the three spots chooses among the submodules X, Y and Z](figures/post_choose.svg)

What I was hoping to see was that the submodules would be "reused:" the coolest result would be that the network would tend to select a single submodule to do the work in all 3 spots. This was, of course, unrealistic, since (as noted before) while a single submodule *could* solve all 3 subproblems, the work being done in spot 1 is different from spots 2 and 3. For the network to settle on a single choice for all 3 would be like it mysteriously finding the common generalization of the problems posed in all three spots (computing Betti numbers of graphs). Cool, but maybe not something to be expected. Here were the results: 

| 20 runs, no incentive | runs | solved | average score |
|---|---|---|---|
| two submodules used (spots 2 and 3 share) | 17 | 17 | 99.98% |
| one submodule in all 3 spots | 3 | 3 | 99.98% |
| three different submodules | 0 | – | – |

This is really cool! As best as I can understand[^4], what's happening is that because parts 2 and 3 are (in theory) really supposed to perform the same simple task (finding the number of connected components in a graph), once one of {X,Y,Z} starts doing this task well, it starts getting favored by both slots. 

Okay, so if I nudge it to reuse by giving it the option, it tends to reuse a little. But what if I nudge it harder by putting reuse into some sort of loss function? I asked Claude to rig something like that up, and (unsurprisingly) the network tended to share more when "nudged" in this way:

| penalty per submodule used | submodules used | runs (of 20) | solved | average score |
|---|---|---|---|---|
| none | one | 3 | 3 | 99.98% |
| none | two | 17 | 17 | 99.98% |
| small (0.05) | one | 13 | 10 | 94.9% |
| small (0.05) | two | 7 | 7 | 99.98% |
| larger (0.2) | one | 20 | 12 | 89.7% |

(Again, "solved" means at least 99% of test surfaces right).

I found this all pretty pleasing, though I'm not sure whether this reuse phenomenon is something that would be particularly practical... if you suspect that the problem you're solving is modular, this can save storing a bunch of (potentially redundant) weights. Or maybe you could sort of test for how modular the (network's solution to the) problem you're solving is? I don't know. But I think it's pretty cool.

## OUTRO

Okay, there was a bunch more fiddling around that I did, but that's the end of the human-written part of this repo. Of course, I've been very vague and left out a lot of detail. If you want to know about more experiments or more about the hypotheses, setups[^5] and results, those are in this repo, but I haven't written more myself about them. You can read Claude's summaries, but (imo) it's probably more efficient to ask pointed questions with your own agent. (And really, you shouldn't do that either---you should just repeat the same type of experiment yourself.)

**END HUMAN-WRITTEN TEXT**

## Finding your way around

*This guide was written by Claude, as were the documents it links to.*

**Start with [EXPERIMENTS.md](EXPERIMENTS.md).** It has a short summary of every experiment, says which ones correspond to Experiments 1–3 above, and links each to its full log.

| if you want | go to |
|---|---|
| results in detail, with tables, limits and commands to reproduce | [surfaces](morse_homology/RESULTS.md), [the earlier simplicial complexes](before_morse/RESULTS.md) |
| predictions written down before most of the surface runs | [HYPOTHESES.md](morse_homology/HYPOTHESES.md) |
| the Morse theory behind the handwired setup | [morse_homology/README.md](morse_homology/README.md) |
| code, training logs and trained weights | [morse_homology/](morse_homology/), [before_morse/](before_morse/) |
| the figures and the scripts that draw them | [figures/](figures/) |
| the machine learning explained from "scratch" | [five pictures](docs/FIVE_PICTURES.md), [crash course](docs/CRASH_COURSE.md) |

To install and run the tests, see [Running the code](EXPERIMENTS.md#running-the-code). Datasets are not included, but the scripts regenerate them.


[^role]: "Claude-guided" might be more appropriate. Or maybe "Claude-assisted self-guided?" My point is, I didn't write any code for this: Claude did all of that. And, further, some of the experiments (or, crucially, controls) were suggested by Claude.
[^diderot]: (translated from Diderot, as quoted by David Corfield in *Towards a Philosophy of Real Mathematics*).
[^betti]: It's not important that you know what this means to read the rest of this post.
[^1]: At this point I've gotten so accustomed to "AI is good at math" that I had forgotten how strong of a possibility this was, which made me feel a little silly.
[^2]: Here "carries" means that there exists an affine transformation W: ℝ<sup>N</sup> → ℝ such that for each v, Wt<sup>v</sup> ≈ 1/|K<sub>v</sub>|. In other words, up to a change of basis, one of the components of t<sup>v</sup> is 1/|K<sub>v</sub>|.
[^3]: This is anachronistic, by the way: the small-network test at the end of Experiment 2 was run after Experiment 3.
[^4]: Of course, "as best as I can understand" may be totally wrong.
[^5]: To be clear, most of the hypotheses and setup choices were by Claude (Opus 5.6). Mostly I said "let's try this, what do you think will happen?"

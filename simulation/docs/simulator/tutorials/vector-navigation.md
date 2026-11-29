# Vector-Based Homing: Path Integration and Steering

This tutorial builds the compass half of an insect-style **path integration** circuit — the mechanism desert ants and bees use to walk home in a straight line after a long, winding foraging trip, without retracing their steps. 
The circuit is based on Stone et al. (2017), *"An Anatomically Constrained Model for Path Integration in the Bee Brain"*, simplified down to the compass-only pathway (no optic-flow speed input — this version reads speed from the wheels instead).

**What you will build**

| Part | What it does |
|------|---------------|
| 1. Path integration | Combine a compass heading and a wheel-speed signal into a running "home vector" memory |
| 2. Homing | Compare that memory against current heading to produce a left/right steering signal |

---

## Background — why a population code?

A heading can be represented three ways: as `(x, y)` coordinates, as `(distance, angle)`, or as the amplitude and phase of a single cosine wave. All three are mathematically equivalent — but only the third is biologically realistic, because real neurons can't fire negative, so no single cell can *be* a signed cosine. Instead, the brain spreads it across a **ring of cells**, each tuned to a different preferred direction, each individually a clipped (half-wave-rectified) cosine. Added together, population-coded directions still add, subtract, and integrate as if they *were* cosines — which is exactly what this circuit relies on at every stage.

The ring in this network has **8 cells**, each one 45° apart.

---

## Part 1 — Path integration

### Step 1 — The compass (`TL`)

Add a **SkyCompassSensor** named `TL`:

| Parameter | Value |
|---|---|
| `n` | 8 |
| `scale` | 1.0 |
| `bias` | 0.0 |
| `phase` | 0.0 |
| `activation` | `relu` |

Each of the 8 `TL` neurons outputs `relu(cos(heading − sun_dir − k·45°))` — a half-wave-rectified cosine bump, zero for any direction more than 90° from current heading. This is the compass's raw signal: clean, but clipped to flat zero over half the ring.

!!! note "Ring neurons ≠ ring attractor"
    Don't confuse this with the biological "ring neurons" (ER neurons) of the ellipsoid body — those are a separate, visual-input cell type. `TL` here plays the role of **E-PG/CL1**, the actual compass-bump population.

!!! tip "Try it out"
    Right-click `TL` in the network window and choose **Add to activation panel**, then switch on [⌨ Manual](../tour.md#manual-mode) and turn the robot in place with `A` / `D`. The bump of activity travels around the 8 neurons as the heading changes, completing one lap per full turn. Driving straight with `W` leaves it where it is: the compass reads heading only, not position.

    To see what the compass is reading, tick **Polarization field** in the [World tab](../tour.md#world-tab). This only draws the sky's polarization pattern in the arena; the compass reads it whether or not it's shown. With the robot standing still, press **↕** next to it and drag to rotate the sky: the bump shifts just as if the robot had turned.

### Step 2 — Clean the bump into a true sinusoid (`CL1`, `TB`)

Add a **RingAttractorLayer** named `CL1` (`n=8`, `tau_rise=0.1`, `tau_decay=0.1`, `activation=relu`, `bias=0.0`). Connect `TL → CL1` with the **One-to-one** preset (Amplitude `1.0`, Offset `0`) — a straight identity relay.

Adding a RingAttractorLayer automatically creates its **self-connection** (`CL1 → CL1`) with a default kernel, so there's nothing to set up. Every weight is zero or negative, and the strongest inhibition goes to cells two steps away:

| Distance around the ring | 0 | 1 | 2 | 3 | 4 |
|---|---|---|---|---|---|
| Weight | 0 | −0.03 | −0.77 | −0.44 | −0.17 |

That inhibition sharpens the bump arriving from `TL` instead of letting the ring fire uniformly. `CL1` has no tonic drive (`bias = 0`), so it doesn't hold a bump on its own: it only shapes what `TL` sends it. To tune the kernel, see the [RingAttractorLayer](../layers/ring_attractor.md) reference.

!!! info "Why clean it up at all?"
    `TL`'s own output is already clipped to zero over half the ring, and a competitive ring attractor's bump is narrow and sharp — neither is a smooth, never-zero sinusoid. The next step needs one.

Now add a **LeakyLayer** named `TB` (`n=8`, `tau_rise=0.1`, `tau_decay=0.1`, `bias=1.5`, `activation=relu`, `scale=0.333333`). Connect `CL1 → TB` with the **Cosine** preset:

| Field | Value |
|---|---|
| Amplitude | 1.0 |
| Phase₀ | 0° |
| Phase step | 45° |
| Bias | 0 |

This makes every `TB` cell a weighted sum of **all eight** `CL1` cells, `W[i,j] = cos((i−j)·45°)` — a circulant cosine kernel. Mathematically, that's a discrete Fourier filter: it keeps only the ring's fundamental (one-bump-per-revolution) component and discards everything else, reconstructing a smooth sinusoid from whatever shape `CL1`'s bump actually has.

`TB`'s own `bias=1.5` and `scale=0.333333` then shift that sinusoid so it never touches zero: `1.5 × 0.333333 = 0.5` exactly, so `TB` oscillates in a band centred on 0.5 (roughly `[0.17, 0.83]`), always positive. That matters downstream, because the next step multiplies `TB` by a speed signal — and a signal that still hit zero at some directions would zero out speed in those directions too.

!!! tip "Try it out: compare `TL`, `CL1` and `TB`"
    Right-click `TL`, `CL1` and `TB` in turn and choose **Add to activation panel**, so the three bar charts sit one above the other. Press **▶ Run**, switch on [⌨ Manual](../tour.md#manual-mode) and turn the robot slowly in place with `A` / `D`. All three bumps travel around the ring together, but each has a different shape:

    - **`TL`** — the raw compass: a wide bump over three or four cells, with the cells on the opposite side of the ring at zero.
    - **`CL1`** — the same bump made narrower: the inhibition between cells silences its flanks, leaving only the one or two cells closest to the heading active.
    - **`TB`** — a smooth cosine spread over the whole ring, peaking where `CL1` peaks and falling off gradually on both sides.

    Stop turning and drive straight with `W`: none of the three changes, because they all encode heading, not position or speed.

### Step 3 — Speed, from the wheels (`Wheels`, `TN2`)

Add a **ProprioceptiveSensor** named `Wheels` reading the `motor` joint (`use_velocity=false`, `scale=1.0`, `bias=0.0`, `activation=linear`) — this is the stand-in for the bee's optic-flow speed signal; a wheeled robot reads wheel rotation instead, which is really closer to a desert ant's *leg-based* stride integrator than to the original bee's visual odometer.

Add a **LeakyLayer** named `TN2` (`n=2`, `tau_rise=0.1`, `tau_decay=0.1`, `bias=0.0`, `activation=relu`). Connect `Wheels → TN2` with a **Manual** matrix where every entry is `0.005`:

$$
W = \begin{pmatrix} 0.005 & 0.005 \\ 0.005 & 0.005 \end{pmatrix}
$$

Both `TN2` cells end up computing the *same* number — `0.005·(v_L + v_R)`, total forward speed — rather than the two differently-tuned channels the real bee circuit uses. That's a deliberate simplification: a wheeled base doesn't have two independent optic-flow axes to split speed across.

!!! tip "Lay the two pathways out in parallel"
    The circuit now has two independent pathways feeding Step 4: heading (`TL → CL1 → TB`) and speed (`Wheels → TN2`). Click **Side View** in the network window's toolbar: it shows each container as a box, with columns from left to right and depth rows from top to bottom. Drag `Wheels` into the same column as `TL`, and `TN2` into the same column as `CL1`, both one depth row below the heading pathway. The two pathways now sit side by side at the same processing stage.

    In the main network view, each column shows its front-most element, with the ones behind it drawn as ghost panels. Move the **Depth** slider in the toolbar to switch between viewing the heading pathway and the speed pathway.

    This only changes how the network is drawn: the columns and depths have no effect on the order in which layers are computed or on what they compute.

### Step 4 — Gate speed by heading (`TBGate`)

Add a **ProductLayer** named `TBGate` (`n=8`, `tau_rise=0`, `tau_decay=0`, `bias=0`, `activation=linear`). A `ProductLayer` **multiplies** the totals of its incoming connections instead of summing them — give it two:

- `TB → TBGate`: **One-to-one** preset, Amplitude `1.0` (identity).
- `TN2 → TBGate`: **Uniform** preset, Amplitude `1.0` — every `TBGate` cell receives `TN2_0 + TN2_1` (both channels, summed, broadcast identically to all 8 cells).

So `TBGate[k] = TB[k] · (TN2_0+TN2_1)` — the instantaneous "am I moving, and which way am I facing" signal for ring position `k`.

!!! info "A part with no direction in it"
    Each `TB` cell is a fixed baseline of 0.5 plus a part that depends on heading: `TB[k] = 0.5 + wave(k)`, where `wave(k)` is positive for cells pointing where the robot is heading, negative for cells pointing away, and averages zero around the ring. Writing `s = TN2_0 + TN2_1` for speed, the product splits the same way:

    `TBGate[k] = 0.5·s + wave(k)·s`

    `wave(k)·s` is the useful part: how much of the current movement goes in direction `k`. `0.5·s` is the same in all 8 cells and only says "the robot is moving". Integrated as it is, it would make every `CPU4` cell rise together, recording distance travelled rather than direction. Step 5 subtracts it.

### Step 5 — Integrate into a home vector (`CPU4`)

Add a **LeakyLayer** named `CPU4` (`n=16`, `tau_rise=0.0`, `tau_decay=0.0`, `bias=0.0`, `activation=hard_sigmoid`, `scale=1.0`, **`x0=0`**, **`output_mode=integral`**).

`CPU4` is split into two hemispheres of 8 cells each. Both receive the same `TBGate` signal, and each gets its own speed channel: `TN2_0` for hemisphere A, `TN2_1` for hemisphere B (since `TN2_0=TN2_1` in this simplified version, the hemispheres end up numerically identical here). Wire two connections:

- `TBGate → CPU4` (**Manual**, weight `-1`): each `TBGate[k]` feeds *both* `CPU4[k]` and `CPU4[k+8]`.
- `TN2 → CPU4` (**Manual**): `TN2_0 → CPU4[0..7]` and `TN2_1 → CPU4[8..15]`, weight `+1` each. Unlike `TN2 → TBGate`, which sums both channels into every cell, each `CPU4` cell gets only **one** channel.

Both matrices are too big to type out cell by cell, but their shape is simple — each is just two 8×8 blocks stacked, written once with rows 0–7 as hemisphere A and rows 8–15 as hemisphere B:

$$
W_{TBGate \to CPU4} = \begin{pmatrix} -I_8 \\ -I_8 \end{pmatrix} \in \mathbb{R}^{16\times8}
\qquad\qquad
W_{TN2 \to CPU4} = \begin{pmatrix} \mathbf{1}_8 & \mathbf{0}_8 \\ \mathbf{0}_8 & \mathbf{1}_8 \end{pmatrix} \in \mathbb{R}^{16\times2}
$$

where $I_8$ is the 8×8 identity (one `-1` per row, on the diagonal within its own 8-column block) and $\mathbf{1}_8$/$\mathbf{0}_8$ are length-8 columns of all-ones/all-zeros. In the weight-matrix editor that's nothing more exotic than the one-to-one diagonals you've already wired in Steps 2–4 — just stamped down twice, once per hemisphere. Here's what each actually looks like in the editor's own **Preview** panel (rows = `CPU4` target, columns = source; red = excitatory, blue = inhibitory):

<div class="grid cards" markdown>

-   **`TBGate → CPU4`**
    {: style="text-align: center;" }

    ![TBGate → CPU4 weight preview: two stacked 8×8 negative identity blocks](../../assets/screenshots/weight_tbgate_cpu4.png)

-   **`TN2 → CPU4`**
    {: style="text-align: center;" }

    ![TN2 → CPU4 weight preview: TN2_0 solid into rows 0–7, TN2_1 solid into rows 8–15](../../assets/screenshots/weight_tn2_cpu4.png)

</div>

Each `CPU4` cell adds up, over time, how far the robot has moved in that cell's direction, with the sign flipped. After a trip, the cells pointing back towards the start are the highest: `CPU4`'s bump points **home**.

!!! note "How `CPU4` integrates"
    **What each cell receives.** As in Step 4, write `s = TN2_0 + TN2_1`. Both `TN2` cells carry the same value (Step 3), so each one is `0.5·s`. `TBGate[k] = s · TB[k]` swings around `0.5·s`, and the `TN2 → CPU4` connection adds back exactly one channel, `0.5·s`. So a cell in hemisphere A receives `TN2_0 − TBGate[k]`, which can be written as

    $$
    \text{input}_k = -\big(\text{TBGate}[k] - 0.5\,s\big) = -s\,\big(\text{TB}[k] - 0.5\big)
    $$

    The two parts do two different jobs:

    - `TBGate[k] − 0.5·s` is the robot's velocity as seen by cell `k`, centred on zero: positive for cells facing the direction of movement, negative for cells facing away, and zero when the robot stands still.
    - The minus sign in front flips it, so cells facing the direction of movement are pushed **down** and cells facing back towards the start are pushed **up**.

    **What integral mode does.** With `output_mode=integral`, `CPU4` doesn't follow its input: it keeps a running total $S_k$ per cell. Every tick it adds `input × dt` to that total, which starts at `x0` (here 0) and only goes back to it when you press **↺ Reset**:

    $$
    S_k(t + \Delta t) = S_k(t) + \text{input}_k(t)\,\Delta t, \qquad S_k(0) = x_0 = 0
    $$

    Summed over all ticks, that is the integral of the input:

    $$
    S_k(t) = -\int_0^t s\,\big(\text{TB}[k] - 0.5\big)\,dt'
    $$

    `TB[k] − 0.5` is approximately a cosine of the angle between the heading $\theta$ and cell `k`'s direction $\theta_k$, with some amplitude $A$ (Step 2), so

    $$
    S_k(t) \approx -A \int_0^t s\,\cos(\theta - \theta_k)\,dt'
    $$

    $s$ is proportional to the robot's speed (Step 3), so $s\cos(\theta - \theta_k)\,dt'$ is proportional to how far the robot moves along direction $\theta_k$ in one tick. The integral is therefore proportional to the robot's total displacement along $\theta_k$, and $S_k$ is that displacement with the sign flipped. Standing still ($s = 0$) adds nothing, so the memory holds. Driving back the way you came adds the opposite amount and undoes it. The bar you see is $\text{CPU4}[k] = \text{hard\_sigmoid}(S_k)$.

    **Why `hard_sigmoid`.** The activation turns the total into the bar you see: `hard_sigmoid(x) = clip(x/6 + 0.5, 0, 1)`. A total of 0 shows as 0.5, so every cell starts at the midpoint, with equal room to move up and down. (This 0.5 is the activation's own offset and is unrelated to `TB`'s 0.5 baseline from Step 2; the two values just happen to match.) Between −3 and +3 the output is a straight line, so a bar's height is proportional to the distance accumulated in its direction. Beyond that it stays at 0 or 1, which gives the memory a finite range: drive far enough in one direction and the aligned cells stop changing. A plain `sigmoid` would bend the response everywhere, so equal distances would no longer give equal changes in the bars.

    ![hard_sigmoid compared with sigmoid: a straight line from 0 at x=−3 to 1 at x=+3, passing through 0.5 at x=0, flat outside](../../assets/figures/hard_sigmoid.svg){ width=480 }

You've now built the full **path integration** half: `TL → CL1 → TB`, `Wheels → TN2`, `TBGate` and `CPU4`.

### Step 6 — Watch it work: drive manually, watch `CPU4` fill up

Add `CPU4` and `TB` to the activation panel, press **▶ Run** and drive with [⌨ Manual](../tour.md#manual-mode). Bars 0–7 are hemisphere A and 8–15 hemisphere B; since `TN2_0 = TN2_1`, the two halves should always look the same.

- **At the start** all 16 bars sit at `0.5`.
- **Drive away in a straight line.** Cells facing the direction of travel sink below `0.5`, cells facing back towards the start rise above it, and the bump grows with distance. Its peak points home. Stop, and the bars freeze.
- **Drive back.** The bump shrinks, and near the start all bars return to about `0.5`. `CPU4` stores displacement, not time spent in each direction, so any loop that ends where it started also leaves it flat.

Compare with `TB`: its bump follows your current heading instantly, while `CPU4` changes only as you move. One is a compass, the other a memory.

---

## Part 2 — Homing: reading the vector back out

`CPU4` holds the home vector, but it's in world (compass) coordinates. Steering needs to know how that compares to **current** heading.

### Step 7 — The pontine cells (`P`)

Add a **LeakyLayer** named `P` (`n=16`, `tau_rise=0.1`, `tau_decay=0.1`, `bias=0.0`, `activation=relu`). Connect `CPU4 → P` with **One-to-one**, Amplitude `1.0` — a plain relay, so `P` carries a copy of `CPU4`. In the next step it feeds each `CPU1` cell the *other* hemisphere's memory, inverted.

### Step 8 — Compare to current heading (`CPU1`)

Add a **LeakyLayer** named `CPU1` (`n=16`, `tau_rise=0.1`, `tau_decay=0.1`, `bias=0.0`, `activation=relu`, `noise_std=0.0` for now — Step 11 adds noise). Wire three incoming connections:

- `P → CPU1`: **One-to-one**, Amplitude `-1`, **Offset `8`** — `W[i,j] = -1` where `j = (i+8) mod 16`. This crosses each hemisphere to the *other* hemisphere's matching ring position, negated.

- `CPU4 → CPU1` (**Manual**, weight `+1`): hemisphere A shifts **+1 ring step** *within its own 8-cell ring* (`CPU1[i]` gets `CPU4[(i+1) mod 8]`, so `CPU1[7]` gets `CPU4[0]` — it wraps, it does not spill into hemisphere B's columns). Hemisphere B shifts **−1 ring step** the same way (`CPU1[i+8]` gets `CPU4[8 + ((i-1) mod 8)]`, so `CPU1[8]` gets `CPU4[15]`) — opposite directions, same 45° magnitude.
- `TB → CPU1` (**Manual**, weight `-1`): the *same* `TB[i]` cell feeds both `CPU1[i]` and `CPU1[i+8]` — current heading, unshifted, subtracted from both hemispheres. Same shape as `TBGate → CPU4` back in Step 5 — two stacked 8×8 negative identity blocks — just `TB` (8 cells) in place of `TBGate` here.

Here's what the three connections look like in the editor's **Preview** panel (rows = `CPU1` target, columns = source; red = excitatory, blue = inhibitory):

| `P → CPU1` | `CPU4 → CPU1` | `TB → CPU1` |
|:---:|:---:|:---:|
| ![P → CPU1 weight preview: two diagonal bands offset by 8, wrapping top-right and bottom-left](../../assets/screenshots/weight_p_cpu1.png){ style="height:200px" } | ![CPU4 → CPU1 weight preview: a red diagonal shifted one column right in the top-left block and one shifted one column left in the bottom-right block, each wrapping within its block](../../assets/screenshots/weight_cpu4_cpu1.png){ style="height:200px" } | ![TB → CPU1 weight preview: two stacked 8×8 negative identity blocks](../../assets/screenshots/weight_tb_cpu1.png){ style="height:200px" } |

Put together (for $i = 0..7$; the shifts wrap within each hemisphere, so read $i+1$ and $i-1$ mod 8):

$$\text{CPU1}[i] = \text{CPU4}[i+1] - \text{P}[i+8] - \text{TB}[i], \qquad \text{CPU1}[i+8] = \text{CPU4}[8 + (i-1)] - \text{P}[i] - \text{TB}[i]$$

The `CPU4` and `P` terms cancel each other's baseline, but `TB`'s 0.5 remains, so the input to each `CPU1` cell sits below zero. Only the cells that the steering signal pushes above zero get through the `relu`.

!!! note "What each connection to `CPU1` does"
    - `CPU4 → CPU1` — the home vector, rotated by +45° in hemisphere A and −45° in hemisphere B.
    - `P → CPU1` — the *unrotated* home vector (the hemispheres are identical, so the other hemisphere's copy is the same memory), subtracted. This removes `CPU4`'s baseline and leaves the difference between the rotated and unrotated vectors — a cosine pointing further out to each side, at about ±112°.
    - `TB → CPU1` — the current heading, subtracted from both hemispheres.

    Each hemisphere ends up holding its own reference direction, one on each side of home, and its sum measures how badly the current heading matches that reference. Facing home, the heading is equally far from both, so the sums are equal and the robot drives straight. With home off to one side, the heading is closer to one reference than the other, so the sums differ and the robot turns.

!!! info "Why the opposite shifts?"
    Shifting `CPU4` by +45° on one side and −45° on the other gives each hemisphere a *different vantage point* on the same stored vector — like sampling it from slightly left-of-centre and slightly right-of-centre. Subtracting the same `TB` from both breaks the left/right symmetry only when current heading doesn't match the stored direction: pointed straight at the goal, the two hemispheres balance; drift off course, and they diverge — exactly the asymmetry a differential-drive steering command needs. With no shift at all, both hemispheres would be identical and there'd be no way to tell left from right.

### Step 9 — Read it out (`Steering`, `Fw`, `motor`)

Stone et al.'s own readout is simple: **sum each hemisphere's `CPU1` activity and subtract**. Here the two wheels do the subtracting: each wheel is driven by one hemisphere's sum, so the difference between the hemispheres becomes the difference between the wheel speeds, which turns the robot.

Add a **LeakyLayer** named `Steering` (`n=2`, `tau_rise=0.1`, `tau_decay=0.1`, `bias=0.0`, `activation=relu`, **`scale=40.0`**). Connect `CPU1 → Steering` with a **Manual** matrix that flat-sums each hemisphere separately: `Steering[0]` gets weight `1` on `CPU1[0..7]` (hemisphere A) and `0` on the rest, and `Steering[1]` gets `1` on `CPU1[8..15]` (hemisphere B). Its time constant smooths the `CPU1` sums, and its `scale` sets the steering gain in one place.

!!! warning "A flat sum doesn't work with a raw cosine"
    Summing a full-period cosine over evenly-spaced ring cells is **always exactly zero**, for any phase — there is nothing a flat sum could ever pick up from a clean, unclipped sinusoid. This only works because `CPU1`'s own `relu` (Step 8) has already clipped the negative half of the wave away; a half-wave-rectified cosine does not sum to zero. If you ever build a readout from a layer that *hasn't* been rectified, project onto a cosine template instead of summing flat, or you'll get zero regardless of the input.

Add a **ConstantLayer** named `Fw` (`n=2`, `value=30.0`) — a constant forward-thrust term that outputs 30 on both channels every step, completely independent of the vector circuit (it has no incoming connections). Finally, add the **MotorLayer** and wire both `Steering → motor` and `Fw → motor` with **One-to-one**, Amplitude `1.0`. The motor layer adds up its inputs, so each wheel gets its hemisphere's steering signal plus the constant 30.

Here's what these connections look like in the editor's **Preview** panel (rows = target, columns = source; red = excitatory):

<div class="grid cards" markdown>

-   **`CPU1 → Steering`**
    {: style="text-align: center;" }

    ![CPU1 → Steering weight preview: row 0 is red over columns 0–7, row 1 is red over columns 8–15](../../assets/screenshots/weight_cpu1_steering.png)

-   **`Steering → motor` and `Fw → motor`**
    {: style="text-align: center;" }

    ![Steering → motor and Fw → motor weight preview: a 2×2 identity](../../assets/screenshots/weight_steering_motor.png)

</div>

### Step 10 — Test it: drive out, let go

Now the full circuit can do what it was built for — or almost.

1. Tick **Trail** in the [World tab](../tour.md#trail-checkbox), so you can see the path the robot takes.
2. Press **▶ Run**, switch on [⌨ Manual](../tour.md#manual-mode) and drive the robot away from its starting position on a winding route — a few turns, a few seconds each.
3. End the trip with the robot facing **to one side** of home (not straight away from it), then switch **⌨ Manual** off and let go. The network takes over and steers the robot back towards the start, by a much shorter route than the one it took out.
4. Press **↺ Reset** and drive out again, but this time end the trip with the robot facing **directly away** from home before letting go. It doesn't turn back: it keeps driving away.

Facing away, the two hemispheres of `CPU1` see the home vector equally far off to the left and to the right, so their sums are the same, both wheels get the same command, and nothing tips the robot one way or the other.

### Step 11 — Add noise, and test again

The fix is to make the two sides a little different at random. Open `CPU1`'s properties and set **`noise_std=2.0`** and **`noise_tau=1.5`**.

!!! info "Why the noise?"
    A heading-error signal built from subtracting cosines has not one but *two* zero-crossings: one where you're facing the goal (a stable point — nudge off it and the signal pushes you back), and one where you're facing **directly away** from it (an unstable point — nudge off it and the correction grows instead of shrinking, but *at* that point the signal is exactly balanced with no inherent left/right bias). The noise kicks the system off that knife-edge, so it commits to turning one way or the other.

!!! note "How the noise is computed"
    The noise is not a fresh random number every tick but a slowly wandering random signal. `noise_std` sets how hard it is kicked at each tick, and `noise_tau` how long it remembers past kicks: a larger `noise_tau` makes it change more slowly and wander further. In a `LeakyLayer` (and every other layer with these settings), each neuron gets its own independent noise $n$, added to its input before the leaky filter.

    At the default time step $\Delta t = 0.01$ s, every tick updates it as

    $$
    n \leftarrow n - \frac{\Delta t}{\tau}\,n + \sigma\,\Delta t\,\xi, \qquad \xi \sim \mathcal{N}(0, 1)
    $$

    with $\sigma$ = `noise_std` and $\tau$ = `noise_tau`. The two terms do separate jobs:

    - $\sigma\,\Delta t\,\xi$ — **the kick.** A new random number is drawn every tick, whatever `noise_tau` is; `noise_std` sets its size. (At other time steps the kick is rescaled so the noise keeps the same size.)
    - $-\frac{\Delta t}{\tau}\,n$ — **the fade.** Each tick, $n$ loses a fraction $\Delta t/\tau$ of its value, so old kicks fade away over about $\tau$ seconds: the bigger `noise_tau`, the more slowly they fade and the longer the noise remembers them.

    The value at any moment is the sum of the recent kicks, the older ones partly faded. With a large $\tau$, many kicks add up before fading, so the noise drifts further and stays on one side longer; with a small $\tau$ it is little more than the latest kick. The typical size of the noise that results is

    $$
    \sigma\,\sqrt{\tau\,\Delta t / 2}
    $$

    which for `noise_std=2.0`, `noise_tau=1.5` is about **0.17** — much smaller than `noise_std` itself, and comparable to the steering signal. With `noise_tau = 0`, the noise is instead drawn fresh every tick with standard deviation `noise_std`.

Repeat Step 10: drive out, and let go facing directly away from home. This time the robot hesitates briefly, commits to one side, turns around and comes back.

Watch what happens when it gets there: the robot doesn't stop, but keeps **circling around the starting spot**. Once it is back, `CPU4` is flat — the home vector is zero, so there is no direction left to steer by, and the noise and the constant forward drive keep it looping. This is exactly what desert ants and bees do: when path integration says they are home but no other sense (a landmark, an odour) shows them the nest, they search in loops around the spot where it should be.

---

## Going further

Fuller versions of this pathway feed `CPU1` into additional `PFL2`, `DNa03` and `DNa02` stages before reaching the motors, rather than the direct `Steering`/`Fw` readout built above. Those stages come from *later* Drosophila connectome studies (Namiki et al. 2018; Rayshubskiy et al. 2020; Mussells Pires et al. 2024) layered on top of Stone et al.'s original 2017 bee model — Stone's own circuit really does stop at `CPU1 → motor` (via one amplifying layer and a constant forward drive), exactly as built above. Adding them is a good next exercise once this version works.

An interactive explorer for the `CPU1` steering computation — sliders for the home-vector and heading cosine waves, live-updating output — lives in this repo's `analysis/vector_navigation/` folder (`cpu1_steering_interactive.py`) if you want to build intuition for Part 2 before wiring it up.

## What to try next

- **[RingAttractorBrain](../ringattractorbrain.md)** — the companion circuit: estimating heading from wheel rotation alone (no compass), using the same ring-population idea.
- **[RingAttractorLayer](../layers/ring_attractor.md)** — full parameter reference and bump-formation checklist for `CL1`.
- **[ProductLayer](../layers/product.md)** — how multiplicative gating (`TBGate`) differs from the usual summed connections.
- **[Wiring Brains](../wiring-brains.md)** — weight-matrix presets (Cosine, One-to-one, Mexican hat, …) in full detail.

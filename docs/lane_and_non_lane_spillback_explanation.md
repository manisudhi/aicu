# Lane and Non-Lane Spillback Explanation

## What the recording shows

The spillback visualization is working. The live 3D recording shows road links turning red, multiple links reaching 100% occupancy, queues exceeding 900 vehicles and backlog reaching 100 vehicles.

The main problem is the interaction between SUMO's signal connections and the project's non-lane traffic representation.

## The lane mismatch

The scene looks lane-free, but SUMO still enforces lane-to-lane signal connections.

SL2015 allows vehicles to move laterally within the road width. It does not remove signal permissions. A vehicle may move sideways inside its approach, but it still cannot cross a red movement connection or enter a full downstream link.

This creates a mismatch.

- The 3D scene makes the road appear to provide flexible lateral space.
- SUMO still restricts vehicles to permitted signal connections.
- A vehicle at the front of an approach can block vehicles behind it.
- Vehicles that appear able to pass around the obstruction remain unable to move if their signal connection or destination link is unavailable.

This is why large queues can remain even when part of the road appears to have usable space.

## What the current red overlay means

The current occupancy overlay is link-level. It colors the whole road edge when downstream storage is full.

It does not yet identify the exact cause of the blockage, such as:

- A right-turn queue at the stop line.
- A through queue behind the right-turn queue.
- A bus occupying the front of the approach.
- A full downstream link.
- A movement conflict inside the junction.

Therefore, the red road correctly means that the link is congested, but it does not explain which movement needs to be released.

## The proposed non-lane behavior

The idea of releasing other compatible traffic when one movement blocks the front of an approach is valid.

For example, if right-turning vehicles occupy the front of an east approach, through traffic may be able to use available lateral space. Releasing that through traffic can prevent unnecessary deadlock.

The rule should not be implemented as unrestricted all-direction green. Allowing every direction simultaneously can create conflicting paths inside the intersection.

The correct design is a conditional permissive release.

## Conditional permissive release

At every signal decision interval, the controller should classify the approach into movement groups.

- Through traffic
- Left-turn traffic
- Right-turn traffic
- Emergency traffic
- Vehicles physically blocking the stop line

The controller should then check:

1. Is the current front movement actually discharging?
2. Is the front movement blocked by downstream storage?
3. Is there free lateral space beside the blocked group?
4. Can another movement cross without conflicting with vehicles already inside the junction?
5. Can the destination link accept additional vehicles?
6. Has the blocked group waited long enough to receive priority?
7. Is an ambulance or bus trapped behind it?

If the answers are safe, the controller can open a short release window for a compatible movement.

```text
Right-turn queue blocks the front
            ↓
Check lateral free space
            ↓
Check movement compatibility
            ↓
Check downstream storage
            ↓
Open a short permissive window
            ↓
Release compatible through or left traffic
            ↓
Return to the protected movement
```

## What the controller should not do

The controller should not simply turn every direction green from one approach.

It should also avoid releasing traffic into a downstream link whose occupancy is already near full. That is the mechanism that creates the visible spillback.

Every release decision should account for:

```text
movement demand
+ lateral free space
+ vehicle composition
+ downstream storage
+ conflict compatibility
+ emergency priority
```

## Recommended action space

The signal agent should eventually be able to choose among these actions:

- Protected phase
- Compatible permissive phase
- Short queue-release window
- Lateral bypass opportunity
- Hold current phase
- Emergency pre-clear
- Spillback hold

This lets the agent reason about situations such as:

> The right-turn group is blocked, but the adjacent through group has space, its destination is available and the paths do not conflict. Open a short release window.

## How the agent should resolve the observed congestion

When a downstream link becomes full, the agent should:

1. Stop feeding the full destination link.
2. Identify which movement is causing the obstruction.
3. Detect whether other vehicles can use lateral space safely.
4. Release compatible traffic through a bounded permissive window.
5. Give priority to buses or ambulances trapped behind the blockage.
6. Coordinate the upstream junction so it does not continue injecting vehicles.
7. Resume normal timing after occupancy falls below the recovery threshold.

## Final diagnosis

The 3D viewer is now showing the congestion correctly. The remaining issue is conceptual.

The simulation combines lane-free visual behavior with lane-based signal permissions. The next traffic-control improvement should bridge those two layers with movement-aware permissive release, conflict checks and downstream-storage awareness.

The solution is a non-lane controller that understands lateral space while respecting signal safety. It should allow vehicles to use available capacity around a blocked movement only when the movement is compatible, the destination link can accept traffic and no emergency or safety rule is violated.

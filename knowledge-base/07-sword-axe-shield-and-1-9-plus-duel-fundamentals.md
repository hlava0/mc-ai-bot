---
title: Sword, Axe, Shield & 1.9+ / 26.2+ Duel Fundamentals
tags: sword, axe, shield, sprint_crit, w_tap, s_tap, 1.9+, 26.2
---
# Sword, Axe, Shield & 26.2+ (1.9+) Duel Fundamentals

## 1. Cooldown Sync, Sprint-Crits & Knockback Timing
In Minecraft 26.2+ (1.9+ combat ruleset), spamming clicks cripples damage and wastes knockback:
- **Cooldown Discipline:** Wait until the attack indicator reaches `>= 92%` before swinging (`LMB`). Never attack during an enemy's hurt invulnerability frames unless timing a Shield stun.
- **Falling Sprint-Crits:** Jump (`Space`) while sprinting toward the target, release sprint briefly or time the strike strictly on the downward arc (`velocity.y < -0.05`) at full swing cooldown for a 1.5x critical hit.
- **W-Tap & S-Tap Sprint Reset:** Briefly release `W` for ~60–80 ms (or tap `S` when inside 2.4 blocks) immediately after landing a melee hit to reset sprint status so the next blow deals full knockback instead of weak knockback.
- **Hit-Selecting & Jump-Resetting:** In even trades, delay the first hit by one tick or execute a timed `Space` jump right on your own hurt tick (`hurt_time >= 6`) to convert horizontal knockback into controllable vertical arc.

## 2. Shield-Disable Axe Swaps & 180° Arc Awareness
- **Shield Stun Combo:** When an opponent holds a Shield within 3.2 blocks, immediately hotbar-swap to your **Axe** (`2`), land a charged strike (`LMB`) to disable their Shield for **5.0 seconds**, then swap right back to **Sword** (`1`) for sweeping/critical combos.
- **180° Shield Cone:** Shields only block attacks originating from within the player's frontal 180° horizontal arc. When an opponent shields, strafe aggressively around their flank (`A` or `D`) to bypass the shield cone or force them to turn into an Axe stun.
- **Offhand Priority (`F`):** In Shield/Axe duels, keep Shield or Golden Apples in offhand above 12 HP; in high-burst Crystal/Mace/SMP fights, prioritize **Totem of Undying** in offhand whenever HP drops or burst threat is visible.

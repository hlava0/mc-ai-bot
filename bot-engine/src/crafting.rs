//! Minecraft 26.2 (protocol 776) 2x2 inventory & 3x3 crafting-table recipe table
//! with recursive sub-crafting planner (e.g., logs -> planks -> sticks -> pickaxe/sword).

use std::collections::HashMap;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Ingredient {
    Exact(i32),
    AnyLog,
    AnyPlanks,
}

impl Ingredient {
    pub fn matches_item(self, item_id: i32) -> bool {
        match self {
            Ingredient::Exact(id) => item_id == id,
            Ingredient::AnyLog => matches!(item_id, 161..=169 | 175..=183),
            Ingredient::AnyPlanks => matches!(item_id, 63..=74),
        }
    }

    pub fn display_name(self) -> &'static str {
        match self {
            Ingredient::AnyLog => "wood logs",
            Ingredient::AnyPlanks => "wood planks",
            Ingredient::Exact(id) => crate::mc_client::mc_item_name(id),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RecipeGrid {
    Grid2x2([Option<Ingredient>; 4]),
    Grid3x3([Option<Ingredient>; 9]),
}

impl RecipeGrid {
    pub fn is_3x3(&self) -> bool {
        matches!(self, RecipeGrid::Grid3x3(_))
    }

    pub fn cells(&self) -> &[Option<Ingredient>] {
        match self {
            RecipeGrid::Grid2x2(c) => c,
            RecipeGrid::Grid3x3(c) => c,
        }
    }
}

#[derive(Debug, Clone)]
pub struct CraftRecipe {
    pub name: &'static str,
    pub aliases: &'static [&'static str],
    pub output_item_id: i32,
    pub output_count: i32,
    pub grid: RecipeGrid,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CraftStep {
    pub recipe_name: &'static str,
    pub output_item_id: i32,
    pub output_count: i32,
    pub grid: RecipeGrid,
    pub times: i32,
}

fn sword_grid(mat: Ingredient) -> RecipeGrid {
    let m = Some(mat);
    let s = Some(Ingredient::Exact(974));
    RecipeGrid::Grid3x3([None, m, None, None, m, None, None, s, None])
}

fn axe_grid(mat: Ingredient) -> RecipeGrid {
    let m = Some(mat);
    let s = Some(Ingredient::Exact(974));
    RecipeGrid::Grid3x3([m, m, None, m, s, None, None, s, None])
}

fn pickaxe_grid(mat: Ingredient) -> RecipeGrid {
    let m = Some(mat);
    let s = Some(Ingredient::Exact(974));
    RecipeGrid::Grid3x3([m, m, m, None, s, None, None, s, None])
}

fn shovel_grid(mat: Ingredient) -> RecipeGrid {
    let m = Some(mat);
    let s = Some(Ingredient::Exact(974));
    RecipeGrid::Grid3x3([None, m, None, None, s, None, None, s, None])
}

fn spear_grid(mat: Ingredient) -> RecipeGrid {
    let m = Some(mat);
    let s = Some(Ingredient::Exact(974));
    RecipeGrid::Grid3x3([None, None, m, None, s, None, s, None, None])
}

fn helmet_grid(mat: Ingredient) -> RecipeGrid {
    let m = Some(mat);
    RecipeGrid::Grid3x3([m, m, m, m, None, m, None, None, None])
}

fn chestplate_grid(mat: Ingredient) -> RecipeGrid {
    let m = Some(mat);
    RecipeGrid::Grid3x3([m, None, m, m, m, m, m, m, m])
}

fn leggings_grid(mat: Ingredient) -> RecipeGrid {
    let m = Some(mat);
    RecipeGrid::Grid3x3([m, m, m, m, None, m, m, None, m])
}

fn boots_grid(mat: Ingredient) -> RecipeGrid {
    let m = Some(mat);
    RecipeGrid::Grid3x3([None, None, None, m, None, m, m, None, m])
}

pub fn all_recipes() -> Vec<CraftRecipe> {
    let planks = Ingredient::AnyPlanks;
    let log = Ingredient::AnyLog;
    let stick = Ingredient::Exact(974);
    let wood = Ingredient::Exact(63);
    let stone = Ingredient::Exact(62);
    let copper = Ingredient::Exact(934);
    let iron = Ingredient::Exact(932);
    let gold = Ingredient::Exact(936);
    let diamond = Ingredient::Exact(926);
    let leather = Ingredient::Exact(1045);

    vec![
        // 2x2 recipes
        CraftRecipe {
            name: "oak_planks",
            aliases: &["planks", "plank", "oak planks", "wood planks"],
            output_item_id: 63,
            output_count: 4,
            grid: RecipeGrid::Grid2x2([Some(log), None, None, None]),
        },
        CraftRecipe {
            name: "stick",
            aliases: &["stick", "sticks"],
            output_item_id: 974,
            output_count: 4,
            grid: RecipeGrid::Grid2x2([Some(planks), None, Some(planks), None]),
        },
        CraftRecipe {
            name: "crafting_table",
            aliases: &["crafting table", "crafting_table", "workbench", "table"],
            output_item_id: 360,
            output_count: 1,
            grid: RecipeGrid::Grid2x2([Some(planks), Some(planks), Some(planks), Some(planks)]),
        },
        CraftRecipe {
            name: "torch",
            aliases: &["torch", "torches"],
            output_item_id: 350,
            output_count: 4,
            grid: RecipeGrid::Grid2x2([Some(Ingredient::Exact(924)), None, Some(stick), None]),
        },
        CraftRecipe {
            name: "blaze_powder",
            aliases: &["blaze powder", "blaze_powder"],
            output_item_id: 1153,
            output_count: 2,
            grid: RecipeGrid::Grid2x2([Some(Ingredient::Exact(1145)), None, None, None]),
        },
        CraftRecipe {
            name: "ender_eye",
            aliases: &["ender eye", "eye of ender", "ender_eye"],
            output_item_id: 1157,
            output_count: 1,
            grid: RecipeGrid::Grid2x2([
                Some(Ingredient::Exact(1144)),
                Some(Ingredient::Exact(1153)),
                None,
                None,
            ]),
        },
        // Utility & PvP 3x3 recipes
        CraftRecipe {
            name: "chest",
            aliases: &["chest", "chests"],
            output_item_id: 359,
            output_count: 1,
            grid: RecipeGrid::Grid3x3([
                Some(planks), Some(planks), Some(planks),
                Some(planks), None, Some(planks),
                Some(planks), Some(planks), Some(planks),
            ]),
        },
        CraftRecipe {
            name: "ender_chest",
            aliases: &["ender chest", "ender_chest", "echest"],
            output_item_id: 467,
            output_count: 1,
            grid: RecipeGrid::Grid3x3([
                Some(Ingredient::Exact(349)), Some(Ingredient::Exact(349)), Some(Ingredient::Exact(349)),
                Some(Ingredient::Exact(349)), Some(Ingredient::Exact(1157)), Some(Ingredient::Exact(349)),
                Some(Ingredient::Exact(349)), Some(Ingredient::Exact(349)), Some(Ingredient::Exact(349)),
            ]),
        },
        CraftRecipe {
            name: "shield",
            aliases: &["shield"],
            output_item_id: 1325,
            output_count: 1,
            grid: RecipeGrid::Grid3x3([
                Some(planks), Some(iron), Some(planks),
                Some(planks), Some(planks), Some(planks),
                None, Some(planks), None,
            ]),
        },
        CraftRecipe {
            name: "bread",
            aliases: &["bread"],
            output_item_id: 981,
            output_count: 1,
            grid: RecipeGrid::Grid3x3([
                None, None, None,
                Some(Ingredient::Exact(980)), Some(Ingredient::Exact(980)), Some(Ingredient::Exact(980)),
                None, None, None,
            ]),
        },
        CraftRecipe {
            name: "golden_apple",
            aliases: &["golden apple", "golden_apple", "gapple"],
            output_item_id: 1014,
            output_count: 1,
            grid: RecipeGrid::Grid3x3([
                Some(gold), Some(gold), Some(gold),
                Some(gold), Some(Ingredient::Exact(921)), Some(gold),
                Some(gold), Some(gold), Some(gold),
            ]),
        },
        CraftRecipe {
            name: "bow",
            aliases: &["bow"],
            output_item_id: 922,
            output_count: 1,
            grid: RecipeGrid::Grid3x3([
                None, Some(stick), Some(Ingredient::Exact(976)),
                Some(stick), None, Some(Ingredient::Exact(976)),
                None, Some(stick), Some(Ingredient::Exact(976)),
            ]),
        },
        CraftRecipe {
            name: "arrow",
            aliases: &["arrow", "arrows"],
            output_item_id: 923,
            output_count: 4,
            grid: RecipeGrid::Grid3x3([
                None, Some(Ingredient::Exact(1010)), None,
                None, Some(stick), None,
                None, Some(Ingredient::Exact(977)), None,
            ]),
        },
        CraftRecipe {
            name: "respawn_anchor",
            aliases: &["respawn anchor", "respawn_anchor", "anchor"],
            output_item_id: 1428,
            output_count: 1,
            grid: RecipeGrid::Grid3x3([
                Some(Ingredient::Exact(1415)), Some(Ingredient::Exact(1415)), Some(Ingredient::Exact(1415)),
                Some(Ingredient::Exact(395)), Some(Ingredient::Exact(395)), Some(Ingredient::Exact(395)),
                Some(Ingredient::Exact(1415)), Some(Ingredient::Exact(1415)), Some(Ingredient::Exact(1415)),
            ]),
        },
        CraftRecipe {
            name: "end_crystal",
            aliases: &["end crystal", "end_crystal", "crystal"],
            output_item_id: 1312,
            output_count: 1,
            grid: RecipeGrid::Grid3x3([
                Some(Ingredient::Exact(222)), Some(Ingredient::Exact(222)), Some(Ingredient::Exact(222)),
                Some(Ingredient::Exact(222)), Some(Ingredient::Exact(1157)), Some(Ingredient::Exact(222)),
                Some(Ingredient::Exact(222)), Some(Ingredient::Exact(1146)), Some(Ingredient::Exact(222)),
            ]),
        },
        // Tools & Weapons
        CraftRecipe { name: "wooden_sword", aliases: &["wooden sword", "wood sword"], output_item_id: 939, output_count: 1, grid: sword_grid(planks) },
        CraftRecipe { name: "wooden_axe", aliases: &["wooden axe", "wood axe"], output_item_id: 942, output_count: 1, grid: axe_grid(planks) },
        CraftRecipe { name: "wooden_pickaxe", aliases: &["wooden pickaxe", "wood pickaxe", "wood pick"], output_item_id: 941, output_count: 1, grid: pickaxe_grid(planks) },
        CraftRecipe { name: "wooden_shovel", aliases: &["wooden shovel", "wood shovel"], output_item_id: 940, output_count: 1, grid: shovel_grid(planks) },
        CraftRecipe { name: "wooden_spear", aliases: &["wooden spear", "wood spear"], output_item_id: 1326, output_count: 1, grid: spear_grid(wood) },
        CraftRecipe { name: "stone_sword", aliases: &["stone sword"], output_item_id: 949, output_count: 1, grid: sword_grid(stone) },
        CraftRecipe { name: "stone_axe", aliases: &["stone axe"], output_item_id: 952, output_count: 1, grid: axe_grid(stone) },
        CraftRecipe { name: "stone_pickaxe", aliases: &["stone pickaxe", "stone pick"], output_item_id: 951, output_count: 1, grid: pickaxe_grid(stone) },
        CraftRecipe { name: "stone_shovel", aliases: &["stone shovel"], output_item_id: 950, output_count: 1, grid: shovel_grid(stone) },
        CraftRecipe { name: "stone_spear", aliases: &["stone spear"], output_item_id: 1327, output_count: 1, grid: spear_grid(stone) },
        CraftRecipe { name: "copper_sword", aliases: &["copper sword"], output_item_id: 944, output_count: 1, grid: sword_grid(copper) },
        CraftRecipe { name: "copper_axe", aliases: &["copper axe"], output_item_id: 947, output_count: 1, grid: axe_grid(copper) },
        CraftRecipe { name: "copper_pickaxe", aliases: &["copper pickaxe", "copper pick"], output_item_id: 946, output_count: 1, grid: pickaxe_grid(copper) },
        CraftRecipe { name: "copper_shovel", aliases: &["copper shovel"], output_item_id: 945, output_count: 1, grid: shovel_grid(copper) },
        CraftRecipe { name: "copper_spear", aliases: &["copper spear"], output_item_id: 1328, output_count: 1, grid: spear_grid(copper) },
        CraftRecipe { name: "iron_sword", aliases: &["iron sword", "sword"], output_item_id: 959, output_count: 1, grid: sword_grid(iron) },
        CraftRecipe { name: "iron_axe", aliases: &["iron axe", "axe"], output_item_id: 962, output_count: 1, grid: axe_grid(iron) },
        CraftRecipe { name: "iron_pickaxe", aliases: &["iron pickaxe", "iron pick", "pickaxe", "pick"], output_item_id: 961, output_count: 1, grid: pickaxe_grid(iron) },
        CraftRecipe { name: "iron_shovel", aliases: &["iron shovel", "shovel"], output_item_id: 960, output_count: 1, grid: shovel_grid(iron) },
        CraftRecipe { name: "iron_spear", aliases: &["iron spear", "spear"], output_item_id: 1329, output_count: 1, grid: spear_grid(iron) },
        CraftRecipe { name: "golden_sword", aliases: &["golden sword", "gold sword"], output_item_id: 954, output_count: 1, grid: sword_grid(gold) },
        CraftRecipe { name: "golden_axe", aliases: &["golden axe", "gold axe"], output_item_id: 957, output_count: 1, grid: axe_grid(gold) },
        CraftRecipe { name: "golden_pickaxe", aliases: &["golden pickaxe", "gold pickaxe", "gold pick"], output_item_id: 956, output_count: 1, grid: pickaxe_grid(gold) },
        CraftRecipe { name: "golden_shovel", aliases: &["golden shovel", "gold shovel"], output_item_id: 955, output_count: 1, grid: shovel_grid(gold) },
        CraftRecipe { name: "golden_spear", aliases: &["golden spear", "gold spear"], output_item_id: 1330, output_count: 1, grid: spear_grid(gold) },
        CraftRecipe { name: "diamond_sword", aliases: &["diamond sword"], output_item_id: 964, output_count: 1, grid: sword_grid(diamond) },
        CraftRecipe { name: "diamond_axe", aliases: &["diamond axe"], output_item_id: 967, output_count: 1, grid: axe_grid(diamond) },
        CraftRecipe { name: "diamond_pickaxe", aliases: &["diamond pickaxe", "diamond pick"], output_item_id: 966, output_count: 1, grid: pickaxe_grid(diamond) },
        CraftRecipe { name: "diamond_shovel", aliases: &["diamond shovel"], output_item_id: 965, output_count: 1, grid: shovel_grid(diamond) },
        CraftRecipe { name: "diamond_spear", aliases: &["diamond spear"], output_item_id: 1331, output_count: 1, grid: spear_grid(diamond) },
        // Armor
        CraftRecipe { name: "leather_helmet", aliases: &["leather helmet", "leather cap"], output_item_id: 982, output_count: 1, grid: helmet_grid(leather) },
        CraftRecipe { name: "leather_chestplate", aliases: &["leather chestplate", "leather tunic"], output_item_id: 983, output_count: 1, grid: chestplate_grid(leather) },
        CraftRecipe { name: "leather_leggings", aliases: &["leather leggings", "leather pants"], output_item_id: 984, output_count: 1, grid: leggings_grid(leather) },
        CraftRecipe { name: "leather_boots", aliases: &["leather boots"], output_item_id: 985, output_count: 1, grid: boots_grid(leather) },
        CraftRecipe { name: "copper_helmet", aliases: &["copper helmet"], output_item_id: 986, output_count: 1, grid: helmet_grid(copper) },
        CraftRecipe { name: "copper_chestplate", aliases: &["copper chestplate"], output_item_id: 987, output_count: 1, grid: chestplate_grid(copper) },
        CraftRecipe { name: "copper_leggings", aliases: &["copper leggings", "copper pants"], output_item_id: 988, output_count: 1, grid: leggings_grid(copper) },
        CraftRecipe { name: "copper_boots", aliases: &["copper boots"], output_item_id: 989, output_count: 1, grid: boots_grid(copper) },
        CraftRecipe { name: "iron_helmet", aliases: &["iron helmet", "helmet"], output_item_id: 994, output_count: 1, grid: helmet_grid(iron) },
        CraftRecipe { name: "iron_chestplate", aliases: &["iron chestplate", "chestplate"], output_item_id: 995, output_count: 1, grid: chestplate_grid(iron) },
        CraftRecipe { name: "iron_leggings", aliases: &["iron leggings", "leggings"], output_item_id: 996, output_count: 1, grid: leggings_grid(iron) },
        CraftRecipe { name: "iron_boots", aliases: &["iron boots", "boots"], output_item_id: 997, output_count: 1, grid: boots_grid(iron) },
        CraftRecipe { name: "golden_helmet", aliases: &["golden helmet", "gold helmet"], output_item_id: 1002, output_count: 1, grid: helmet_grid(gold) },
        CraftRecipe { name: "golden_chestplate", aliases: &["golden chestplate", "gold chestplate"], output_item_id: 1003, output_count: 1, grid: chestplate_grid(gold) },
        CraftRecipe { name: "golden_leggings", aliases: &["golden leggings", "gold leggings"], output_item_id: 1004, output_count: 1, grid: leggings_grid(gold) },
        CraftRecipe { name: "golden_boots", aliases: &["golden boots", "gold boots"], output_item_id: 1005, output_count: 1, grid: boots_grid(gold) },
        CraftRecipe { name: "diamond_helmet", aliases: &["diamond helmet"], output_item_id: 998, output_count: 1, grid: helmet_grid(diamond) },
        CraftRecipe { name: "diamond_chestplate", aliases: &["diamond chestplate"], output_item_id: 999, output_count: 1, grid: chestplate_grid(diamond) },
        CraftRecipe { name: "diamond_leggings", aliases: &["diamond leggings", "diamond pants"], output_item_id: 1000, output_count: 1, grid: leggings_grid(diamond) },
        CraftRecipe { name: "diamond_boots", aliases: &["diamond boots"], output_item_id: 1001, output_count: 1, grid: boots_grid(diamond) },
    ]
}

pub fn find_recipe(query: &str, recipes: &[CraftRecipe]) -> Option<usize> {
    let q = query.trim().to_lowercase().replace('_', " ");
    if q.is_empty() {
        return None;
    }
    // Exact alias match first
    for (idx, r) in recipes.iter().enumerate() {
        if r.name.replace('_', " ") == q || r.aliases.iter().any(|&a| a == q) {
            return Some(idx);
        }
    }
    // Longest alias contained in query (so "diamond sword" beats "sword")
    recipes
        .iter()
        .enumerate()
        .filter_map(|(idx, r)| {
            r.aliases
                .iter()
                .filter(|&&a| q.contains(a))
                .map(|a| (idx, a.len()))
                .max_by_key(|&(_, len)| len)
        })
        .max_by_key(|&(_, len)| len)
        .map(|(idx, _)| idx)
}

fn recipe_for_output(output_id: i32, recipes: &[CraftRecipe]) -> Option<usize> {
    recipes.iter().position(|r| r.output_item_id == output_id)
}

fn count_matching(counts: &HashMap<i32, i32>, ing: Ingredient) -> i32 {
    counts
        .iter()
        .filter(|(&id, &cnt)| cnt > 0 && ing.matches_item(id))
        .map(|(_, &cnt)| cnt)
        .sum()
}

fn consume_matching(counts: &mut HashMap<i32, i32>, ing: Ingredient, mut need: i32) -> bool {
    if count_matching(counts, ing) < need {
        return false;
    }
    let keys: Vec<i32> = counts
        .iter()
        .filter(|(&id, &cnt)| cnt > 0 && ing.matches_item(id))
        .map(|(&id, _)| id)
        .collect();
    for k in keys {
        if need <= 0 {
            break;
        }
        if let Some(entry) = counts.get_mut(&k) {
            let take = (*entry).min(need);
            *entry -= take;
            need -= take;
        }
    }
    need == 0
}

fn ensure_ingredient_available(
    ing: Ingredient,
    need: i32,
    counts: &mut HashMap<i32, i32>,
    recipes: &[CraftRecipe],
    steps: &mut Vec<CraftStep>,
    depth: u8,
) -> Result<(), String> {
    let have = count_matching(counts, ing);
    if have >= need {
        return Ok(());
    }
    let shortfall = need - have;
    if depth >= 5 {
        return Err(format!("need {shortfall}x {}", ing.display_name()));
    }
    let sub_idx = match ing {
        Ingredient::AnyPlanks => recipe_for_output(63, recipes),
        Ingredient::Exact(id) => recipe_for_output(id, recipes),
        Ingredient::AnyLog => None,
    };
    let Some(idx) = sub_idx else {
        return Err(format!("need {shortfall}x {}", ing.display_name()));
    };
    let sub = &recipes[idx];
    let batches = (shortfall + sub.output_count - 1) / sub.output_count;
    plan_recipe_idx(idx, batches, counts, recipes, steps, depth + 1)
}

fn plan_recipe_idx(
    idx: usize,
    batches: i32,
    counts: &mut HashMap<i32, i32>,
    recipes: &[CraftRecipe],
    steps: &mut Vec<CraftStep>,
    depth: u8,
) -> Result<(), String> {
    let r = &recipes[idx];
    let mut reqs: Vec<(Ingredient, i32)> = Vec::new();
    for cell in r.grid.cells().iter().flatten() {
        if let Some(existing) = reqs.iter_mut().find(|(i, _)| *i == *cell) {
            existing.1 += batches;
        } else {
            reqs.push((*cell, batches));
        }
    }
    for (ing, req_cnt) in &reqs {
        ensure_ingredient_available(*ing, *req_cnt, counts, recipes, steps, depth)?;
    }
    for (ing, req_cnt) in &reqs {
        if !consume_matching(counts, *ing, *req_cnt) {
            return Err(format!("need {}x {}", req_cnt, ing.display_name()));
        }
    }
    *counts.entry(r.output_item_id).or_insert(0) += r.output_count * batches;
    if let Some(prev) = steps.last_mut().filter(|s| s.recipe_name == r.name) {
        prev.times += batches;
    } else {
        steps.push(CraftStep {
            recipe_name: r.name,
            output_item_id: r.output_item_id,
            output_count: r.output_count,
            grid: r.grid.clone(),
            times: batches,
        });
    }
    Ok(())
}

/// Plans concrete 2x2 / 3x3 crafting steps (including recursive intermediate crafts)
/// from the live player inventory `inv` (slots 9..45).
/// Returns `(ordered_steps, needs_crafting_table)` or a clear `Err("need ...")` message.
pub fn plan_craft_steps(
    query: &str,
    desired_items: i32,
    inv: &HashMap<u16, (i32, i32)>,
    has_nearby_table: bool,
) -> Result<(Vec<CraftStep>, bool), String> {
    let recipes = all_recipes();
    let Some(target_idx) = find_recipe(query, &recipes) else {
        return Err(format!("don't know recipe for '{}'", query.trim()));
    };

    let mut counts: HashMap<i32, i32> = HashMap::new();
    for slot in 9u16..45 {
        if let Some(&(id, cnt)) = inv.get(&slot) {
            if id > 0 && cnt > 0 {
                *counts.entry(id).or_insert(0) += cnt;
            }
        }
    }

    let mut steps = Vec::new();
    let target = &recipes[target_idx];
    let batches = ((desired_items.max(1)) + target.output_count - 1) / target.output_count;
    plan_recipe_idx(target_idx, batches, &mut counts, &recipes, &mut steps, 0)?;

    let needs_table = steps.iter().any(|s| s.grid.is_3x3());
    if needs_table && !has_nearby_table && counts.get(&360).copied().unwrap_or(0) <= 0 {
        if let Some(tbl_idx) = recipe_for_output(360, &recipes) {
            let mut table_steps = Vec::new();
            // Plan crafting a crafting_table first on the original inventory? Easier: plan on a clone of remaining `counts`!
            if plan_recipe_idx(tbl_idx, 1, &mut counts, &recipes, &mut table_steps, 0).is_ok() {
                // Prepend crafting table before the 3x3 target steps
                let mut combined = table_steps;
                combined.extend(steps);
                return Ok((combined, true));
            }
        }
        return Err("no crafting table nearby and need 4 planks to craft one".to_string());
    }

    Ok((steps, needs_table))
}

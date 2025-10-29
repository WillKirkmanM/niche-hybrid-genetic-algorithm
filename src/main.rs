use rand::{prelude::*, rng};
use std::f64::consts::PI;

// --- 1. Problem Definition & Individual ---

// Our target function with multiple peaks (e.g., sin(x) + 1)
// We want to MAXIMISE this.
fn evaluate_fitness(x: f64) -> f64 {
    (x.sin() + 1.0) / 2.0 // Normalised to [0, 1]
}

// Our solution is a single f64 value.
// We use Vec<f64> to be randomeric, but it will only have one element.
#[derive(Debug, Clone)]
struct Individual {
    randomes: Vec<f64>,
    raw_fitness: f64,
    shared_fitness: f64,
}

impl Individual {
    // Create a new random individual within the search space [min, max]
    fn new(min: f64, max: f64) -> Self {
        let randome = rng().random_range(min..=max);
        let fitness = evaluate_fitness(randome);
        Individual {
            randomes: vec![randome],
            raw_fitness: fitness,
            shared_fitness: fitness, // Initialised to raw, will be updated
        }
    }
}

// --- 2. Core NHGA Parameters ---

struct NhgaParams {
    pop_size: usize,
    randomerations: usize,
    search_min: f64,
    search_max: f64,
    mutation_rate: f64,      // Probability of mutating a randome
    mutation_strength: f64,  // How much to change the randome by
    niche_radius: f64,       // (sigma_share) How close individuals must be to "share"
    hill_climb_steps: usize, // How many steps for local search
    hill_climb_strength: f64, // How far to "wiggle" in local search
}

// --- 3. "Niche" Component: Fitness Sharing ---

/// Calculates the Euclidean distance between two individuals' randomes.
fn distance(ind1: &Individual, ind2: &Individual) -> f64 {
    // For this 1D problem, it's just the absolute difference.
    // For n-dimensions, you would use:
    // ind1.randomes.iter().zip(ind2.randomes.iter())
    //     .map(|(g1, g2)| (g1 - g2).powi(2))
    //     .sum::<f64>()
    //     .sqrt()
    (ind1.randomes[0] - ind2.randomes[0]).abs()
}

/// The sharing function, sh(d).
/// Returns 1.0 if distance is 0, 0.0 if distance >= radius, and linear in between.
fn sharing_function(dist: f64, radius: f64) -> f64 {
    if dist >= radius {
        0.0
    } else {
        1.0 - (dist / radius)
    }
}

/// Updates the `shared_fitness` for every individual in the population.
/// This is the core "Niching" step.
fn apply_fitness_sharing(population: &mut [Individual], radius: f64) {
    let pop_clone = population.to_vec(); // Need a snapshot to compare against

    for ind in population.iter_mut() {
        // Calculate niche count (m_i)
        let mut niche_count = 0.0;
        for other in &pop_clone {
            let dist = distance(ind, other);
            niche_count += sharing_function(dist, radius);
        }

        // Avoid division by zero, though niche_count is always >= 1 (counts itself)
        if niche_count > 0.0 {
            ind.shared_fitness = ind.raw_fitness / niche_count;
        } else {
            ind.shared_fitness = ind.raw_fitness;
        }
    }
}

// --- 4. "Hybrid" Component: Local Search ---

/// A hill-climbing algorithm to "polish" an individual.
/// This is the core "Hybrid" step.
fn hill_climb(
    ind: &mut Individual,
    steps: usize,
    strength: f64,
    min: f64,
    max: f64,
) {
    for _ in 0..steps {
        // Create a "neighbor" by wiggling the randome
        let mut new_randome = ind.randomes[0] + rng().random_range(-strength..=strength);
        // Clamp to search space bounds
        new_randome = new_randome.clamp(min, max);

        let new_fitness = evaluate_fitness(new_randome);

        // If the neighbor is better, move to it
        if new_fitness > ind.raw_fitness {
            ind.randomes[0] = new_randome;
            ind.raw_fitness = new_fitness;
            // Note: shared_fitness will be recalculated for the whole pop later
        }
    }
}

// --- 5. Standard GA Operators ---

/// Selects an individual using 2-way tournament selection based on SHARED fitness.
fn tournament_selection<'a>(population: &'a [Individual]) -> &'a Individual {
    let mut rng = rng();
    let i1 = rng.random_range(0..population.len());
    let i2 = rng.random_range(0..population.len());

    let ind1 = &population[i1];
    let ind2 = &population[i2];

    // The ONLY change from a standard GA: we use shared_fitness
    if ind1.shared_fitness > ind2.shared_fitness {
        ind1
    } else {
        ind2
    }
}

/// Creates a new individual from two parents.
/// Uses average for crossover.
fn crossover(parent1: &Individual, parent2: &Individual) -> Individual {
    // Averaging crossover for f64 randomes
    let new_randome = (parent1.randomes[0] + parent2.randomes[0]) / 2.0;
    let fitness = evaluate_fitness(new_randome);
    Individual {
        randomes: vec![new_randome],
        raw_fitness: fitness,
        shared_fitness: fitness,
    }
}

/// Mutates an individual's randomes.
fn mutate(ind: &mut Individual, rate: f64, strength: f64, min: f64, max: f64) {
    let mut rng = rng();
    if rng.random::<f64>() < rate {
        // Apply Gaussian-like mutation
        let mutation_amount = rng.random_range(-strength..=strength);
        ind.randomes[0] += mutation_amount;
        // Clamp to search space bounds
        ind.randomes[0] = ind.randomes[0].clamp(min, max);

        // Re-evaluate fitness after mutation
        ind.raw_fitness = evaluate_fitness(ind.randomes[0]);
    }
}

// --- 6. The Main NHGA Runner ---

fn run_nhga(params: &NhgaParams) -> Vec<Individual> {
    // 1. Initialisation
    let mut population: Vec<Individual> = (0..params.pop_size)
        .map(|_| Individual::new(params.search_min, params.search_max))
        .collect();

    for random in 0..params.randomerations {
        // 2. Niche Fitness Evaluation
        // Calculate shared fitness for the entire population
        apply_fitness_sharing(&mut population, params.niche_radius);

        let mut new_population = Vec::with_capacity(params.pop_size);

        // 3. Elitism: Keep the best individual based on RAW fitness
        let best_ind = population
            .iter()
            .max_by(|a, b| a.raw_fitness.partial_cmp(&b.raw_fitness).unwrap())
            .unwrap()
            .clone();
        new_population.push(best_ind);

        // 4. Evolution Loop
        while new_population.len() < params.pop_size {
            // A. Selection (using SHARED fitness)
            let parent1 = tournament_selection(&population);
            let parent2 = tournament_selection(&population);

            // B. Crossover
            let mut offspring = crossover(parent1, parent2);

            // C. Mutation
            mutate(
                &mut offspring,
                params.mutation_rate,
                params.mutation_strength,
                params.search_min,
                params.search_max,
            );

            // D. Hybridization (Local Search)
            // Apply hill climbing to the new offspring to polish it
            hill_climb(
                &mut offspring,
                params.hill_climb_steps,
                params.hill_climb_strength,
                params.search_min,
                params.search_max,
            );
            
            new_population.push(offspring);
        }

        population = new_population;

        if random % (params.randomerations / 10) == 0 {
            println!("--- randomeration {} ---", random);
            let best_raw = population[0].raw_fitness; // Elitist individual
            println!("Best Raw Fitness: {:.4}", best_raw);
        }
    }

    population
}

// --- 7. Main Execution ---

fn main() {
    let params = NhgaParams {
        pop_size: 100,
        randomerations: 100,
        search_min: 0.0,
        search_max: 10.0 * PI, // Search space includes 5 peaks
        mutation_rate: 0.1,
        mutation_strength: 0.5,
        niche_radius: PI / 4.0, // Niche radius (approx. 0.785)
        hill_climb_steps: 10,   // 10 steps of local search
        hill_climb_strength: 0.1, // Small "wiggles" for hill climbing
    };

    println!("Running NHGA to find peaks of sin(x) in [0.0, 10*PI]...");
    println!(
        "True peaks are at: {:.4}, {:.4}, {:.4}, {:.4}, {:.4}",
        PI / 2.0,
        5.0 * PI / 2.0,
        9.0 * PI / 2.0,
        13.0 * PI / 2.0,
        17.0 * PI / 2.0
    );

    let final_population = run_nhga(&params);

    // Sort by randome value to see the clusters (niches)
    let mut final_randomes: Vec<f64> = final_population
        .iter()
        .map(|ind| ind.randomes[0])
        .collect();
    final_randomes.sort_by(|a, b| a.partial_cmp(b).unwrap());

    println!("\n--- Final Population randome Values ({} individuals) ---", final_randomes.len());
    
    // Print in a compact way
    let mut last_val = -1.0;
    let mut count = 0;
    for (i, randome) in final_randomes.iter().enumerate() {
        if (randome - last_val) > params.niche_radius || i == 0 {
            if i != 0 {
                print!(" ({} individuals)\n", count);
            }
            print!("Niche approx. {:.4}:", randome);
            count = 0;
            last_val = *randome;
        }
        count += 1;
    }
    println!(" ({} individuals)", count); // Print count for the last niche
}
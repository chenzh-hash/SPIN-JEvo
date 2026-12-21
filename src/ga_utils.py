import random
def generate_mutated_sequence(protein_sequence):
    # Convert the protein sequence to a list for easier manipulation
    mutated_sequence = list(protein_sequence)

    # Randomly decide whether to mutate, insert, or delete an amino acid
    action = random.choice(['mutate', 'insert', 'delete'])

    if action == 'mutate':
        # Randomly mutate one amino acid
        index = random.randint(0, len(mutated_sequence) - 1)
        amino_acids = ['A', 'R', 'N', 'D', 'C', 'Q', 'E', 'G', 'H', 'I', 'L', 'K', 'M', 'F', 'P', 'S', 'T', 'W', 'Y',
                       'V']
        new_amino_acid = random.choice(amino_acids)
        mutated_sequence[index] = new_amino_acid
    elif action == 'insert':
        # Randomly insert one amino acid at a random position
        index = random.randint(0, len(mutated_sequence))
        amino_acids = ['A', 'R', 'N', 'D', 'C', 'Q', 'E', 'G', 'H', 'I', 'L', 'K', 'M', 'F', 'P', 'S', 'T', 'W', 'Y',
                       'V']
        new_amino_acid = random.choice(amino_acids)
        mutated_sequence.insert(index, new_amino_acid)
    elif len(mutated_sequence)>=10:
        # Randomly delete one amino acid
        index = random.randint(0, len(mutated_sequence) - 1)
        mutated_sequence.pop(index)

    # Convert the mutated sequence back to a string
    return ''.join(mutated_sequence)


def mutate_crossover(parent1, parent2):
    # Define the mutation rate and crossover rate
    mutation_rate = 0.02
    parent1=generate_mutated_sequence(parent1)
    parent2=generate_mutated_sequence(parent2)
    #crossover_rate = 0.2
    parent_long = parent1 if len(parent1) >= len(parent2) else parent2
    parent_short = parent1 if len(parent1) < len(parent2) else parent2
    # Select the crossover points
    num_crossover_points = 1  # Ensure num_crossover_points is even
    crossover_points = random.randint(1, len(parent_short) - 1)
    # crossover_points = sorted(crossover_points)
    # Perform crossover
    child = list(parent1)

    child[crossover_points:] = list(parent2)[crossover_points:]

    for i in range(len(child)):
        if random.random() < mutation_rate:
            amino_acid = random.choice('ACDEFGHIKLMNPQRSTVWY')
            child[i] = amino_acid
    child = ''.join(child)
    return child
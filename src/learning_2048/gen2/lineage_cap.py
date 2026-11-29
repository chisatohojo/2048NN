"""Founder tracking and capped mutation-parent tournaments."""

from collections import Counter

from .evolution import new_individual

POPULATION = 32
MUTANT_COUNT = 29
FOUNDER_CAP = 16


def founder_id(individual_id):
    return f"founder:{individual_id}"


def inherited_founders(children, parents):
    return {
        child.id: parents[child.parent_id] if child.parent_id else founder_id(child.id)
        for child in children
    }


def tournament(eligible, assessments, rng):
    if not eligible:
        raise ValueError("No eligible mutation parent")
    # The original tournament draws three distinct individuals. Retain sampling
    # without replacement and use the entire pool when fewer than three remain.
    positions = rng.choice(len(eligible), size=min(3, len(eligible)), replace=False)
    return min(
        (eligible[i] for i in positions),
        key=lambda person: (-assessments[person.id]["fitness"], person.id),
    )


def capped_population(population, assessments, rng, founders):
    identities = {person.id for person in population}
    generation = population[0].generation if population else -1
    if (
        len(population) != POPULATION
        or len(identities) != POPULATION
        or identities != assessments.keys()
        or identities != founders.keys()
        or any(person.generation != generation for person in population)
    ):
        raise ValueError("Selection requires 32 assessed individuals and their founders")
    if len(set(founders.values())) * FOUNDER_CAP < MUTANT_COUNT:
        raise ValueError("Founder capacity cannot fill the mutation quota")

    elite = min(population, key=lambda person: (-assessments[person.id]["fitness"], person.id))
    children = [new_individual(generation + 1, 0, rng, "elite", elite)]
    counts = Counter()
    restricted = 0
    short_tournaments = 0
    for slot in range(1, MUTANT_COUNT + 1):
        eligible = [person for person in population if counts[founders[person.id]] < FOUNDER_CAP]
        parent = tournament(eligible, assessments, rng)
        children.append(new_individual(generation + 1, slot, rng, "mutation", parent))
        counts[founders[parent.id]] += 1
        restricted += len(eligible) != len(population)
        short_tournaments += len(eligible) < 3
    for slot in range(MUTANT_COUNT + 1, POPULATION):
        children.append(new_individual(generation + 1, slot, rng, "immigrant"))
    return children, {
        "founder_by_individual": inherited_founders(children, founders),
        "mutation_children_by_founder": dict(counts),
        "restricted_tournaments": restricted,
        "short_tournaments": short_tournaments,
    }


class CapSelection:
    """One deterministic transition at a time, with a checkpointable founder map."""

    def __init__(self):
        self.metadata = None

    def at_generation(self, generation, identities):
        if generation == 0:
            return {
                "founder_by_individual": {ident: founder_id(ident) for ident in identities},
                "mutation_children_by_founder": {},
                "restricted_tournaments": 0,
                "short_tournaments": 0,
            }
        if self.metadata is None or self.metadata["founder_by_individual"].keys() != set(
            identities
        ):
            raise ValueError("Missing founder state for the current population")
        return self.metadata

    def __call__(self, population, assessments, rng):
        previous = self.at_generation(population[0].generation, [p.id for p in population])
        children, self.metadata = capped_population(
            population, assessments, rng, previous["founder_by_individual"]
        )
        return children

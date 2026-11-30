"""Variable names shared by the notebooks."""

# response: infection status determined by the parasitologists (flotation), 0/1
RESPONSE = "parasite_expert"

# questionnaire variables, grouped by topic
DESCRIPTIVE_VARIABLES = ["weight_kg", "breed", "sex_v2", "age", "federal_state"]
ACTIVITY_VARIABLES = ["abroad", "housing", "other_animals", "activities", "hunting"]
SYMPTOM_VARIABLES = [
    "vomiting",
    "diarrhea",
    "stool_consistency",
    "stool_color",
    "stool_blood",
    "bowel_sounds",
    "flatulence",
]
CONDITION_VARIABLES = [
    "polyuria_polydipsia",
    "appetite",
    "lethargy",
    "cough",
    "skin_changes",
    "acute_illness",
    "chronic_illness",
    "weight_loss",
]
CARE_VARIABLES = [
    "diet_dry_food",
    "diet_wet_food",
    "regular_deworming",
    "diet_homemade",
    "barf",
    "diet_treats",
]

# columns that are not candidate predictors (identifiers, outcomes, dates, unused)
NON_PREDICTORS = [
    "id",
    "parasite_expert",
    "parasite_expert_species_count",
    "parasite_ai",
    "pooled",
    "birth_date",
    "questionnaire",
    "last_praziquantel",
    "last_fenbendazole",
    "sex",
]

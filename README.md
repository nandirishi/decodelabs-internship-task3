# Task 3 - Recommendation Engine

This folder contains `project3_recommendation.py`, a simple recommendation pipeline that matches a user skill profile to job role descriptions using TF-IDF and cosine similarity.

## Overview

- Prompts the user for three technical proficiencies.
- Builds a small job role corpus with metadata features.
- Uses `TfidfVectorizer` to vectorize text.
- Computes cosine similarity between the user profile and job roles.
- Displays the top 3 role matches with percentage scores.

## Usage

1. Open a terminal in `task3`.
2. Run:
   ```bash
   python project3_recommendation.py
   ```
3. Enter three technical skills when prompted.
4. Review the personalized role recommendations.

## Requirements

- Python
- `pandas`
- `numpy`
- `scikit-learn`

## Author

- Rishika Nandi (CSE AI & ML, KIIT University)
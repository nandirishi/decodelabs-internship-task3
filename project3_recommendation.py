"""
DecodeLabs Industrial Training Track - Project 3
Algorithmic Tech Stack Recommendation Framework
Author: Rishika Nandi (CSE AI & ML, KIIT University)
"""

import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

def pipeline_recommendation_engine():
    print("========================================================")
    print("      DECODELABS DIGITAL MATCHMAKER PIPELINE ACTIVE     ")
    print("========================================================")
    
    # Establishing mock structured item profiles replicating 'raw_skills.csv' parameters
    career_repository = {
        'Job_Role': ['Data Scientist', 'DevOps Engineer', 'Backend Developer', 'Frontend Developer', 'Cybersecurity Analyst'],
        'Metadata_Features': [
            'python sql machine learning data analysis pandas tracking optimization algorithms tensors',
            'aws docker kubernetes automation ci/cd git cloud engineering scripts pipeline serverless',
            'java python sql apis spring boot databases structures backend code architecture microservices',
            'javascript react html css web design frontend components framework typescript ui ux vdom',
            'networking security firewalls linux pen testing encryption compliance wireshark auditing'
        ]
    }
    roles_dataframe = pd.DataFrame(career_repository)
    
    # --------------------------------------------------
    # STAGE 1: INGESTION (Bypassing User Cold Start Anomalies)
    # --------------------------------------------------
    print("--- Professional Technical Onboarding Survey ---")
    print("Input a minimum of 3 specific technical domain proficiencies to initialize vector alignment.\n")
    proficiency_1 = input("Primary Competency Element: ").strip()
    proficiency_2 = input("Secondary Competency Element: ").strip()
    proficiency_3 = input("Tertiary Competency Element: ").strip()
    
    unified_user_profile = f"{proficiency_1} {proficiency_2} {proficiency_3}"
    print(f"\n--> [INPUT] Multi-dimensional array vector mapped: '{unified_user_profile}'")
    
    # Injecting the profile element to unify vocabularies smoothly across token boundaries
    combined_corpus = pd.concat([roles_dataframe['Metadata_Features'], pd.Series([unified_user_profile])], ignore_index=True)
    
    # --------------------------------------------------
    # STAGE 2: MATHEMATICAL FEATURE SCORING (TF-IDF & COSINE)
    # --------------------------------------------------
    # Instantiating vector weightings (logarithmically dampening generic vocabulary constraints)
    text_vectorizer = TfidfVectorizer(stop_words='english')
    weighted_tfidf_matrix = text_vectorizer.fit_transform(combined_corpus)
    
    # Splitting domain matrices from the target user criteria array
    item_feature_vectors = weighted_tfidf_matrix[:-1]
    target_user_vector = weighted_tfidf_matrix[-1]
    
    # Computing exact angular cosine orientation metrics across item dimensional domains
    relative_alignment_scores = cosine_similarity(target_user_vector, item_feature_vectors).flatten()
    roles_dataframe['Preference_Alignment_Index'] = relative_alignment_scores
    
    # --------------------------------------------------
    # STAGES 3 & 4: RANKING, SORTING, AND TOP-N FILTERING
    # --------------------------------------------------
    # Sorting vector properties descending to position high affinity metrics first
    ranked_dataframe = roles_dataframe.sort_values(by='Preference_Alignment_Index', ascending=False)
    
    print("\n========================================================")
    print("        TOP-3 PERSONALIZED CAREER ALIGNMENTS             ")
    print("========================================================")
    
    # Filtering matrix collections down to the definitive top 3 results to isolate noise
    top_n_collection = ranked_dataframe.head(3)
    
    for record_id, data_row in top_n_collection.iterrows():
        percentage_match = data_row['Preference_Alignment_Index'] * 100
        print(f"🎯 Candidate Track: {data_row['Job_Role']}")
        print(f"   Mathematical Compatibility Match: {percentage_match:.2f}%")
        print(f"   Associated Target Class Metadata: {data_row['Metadata_Features']}\n")

if __name__ == "__main__":
    pipeline_recommendation_engine()
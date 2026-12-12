"""
Project 3: Tech Stack Recommender (DecodeLabs) - content-based filtering
Job roles are the "items"; the user's skills form the profile.

IPO / 4-step pipeline
  1. INGESTION : accept >= 3 skills, normalise them into the dataset vocabulary
  2. SCORING   : TF-IDF vectors + cosine similarity against every role
  3. SORTING   : descending by score
  4. FILTERING : keep the Top-N (default 3)

Usage:  python tech_stack_recommender.py                  (interactive)
        python tech_stack_recommender.py python "cloud computing" automation
"""
import csv
import os
import sys

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

CSV_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "raw_skills.csv")
TOP_N = 3
MIN_INPUTS = 3

# Naming mismatches break the similarity math, so map common aliases to the
# exact vocabulary used in the dataset.
ALIASES = {
    "cloud": "cloud computing", "ml": "machine learning", "k8s": "kubernetes",
    "ds": "data structures", "dsa": "algorithms", "js": "javascript",
    "ts": "typescript", "node": "node.js", "nodejs": "node.js", "api": "apis",
    "rest": "apis", "cicd": "ci/cd", "ci cd": "ci/cd", "dl": "deep learning",
    "tf": "tensorflow", "viz": "data visualization", "stats": "statistics",
    "pen testing": "penetration testing", "pentest": "penetration testing",
    "frontend": "html", "web design": "html", "gcp": "cloud computing",
    "scripting": "bash", "analysis": "data analysis", "math": "mathematics",
}


def load_roles(path=CSV_PATH):
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    names = [r["role"] for r in rows]
    skills = [[s.strip().lower() for s in r["skills"].split(";")] for r in rows]
    return names, skills


def normalise(raw, vocab):
    """Lowercase/strip, resolve aliases, split into (recognised, unknown)."""
    ok, unknown = [], []
    for item in raw:
        s = " ".join(item.lower().split())
        s = ALIASES.get(s, s)
        (ok if s in vocab else unknown).append(s if s in vocab else item.strip())
    return list(dict.fromkeys(ok)), unknown


def recommend(user_skills, roles, role_skills, top_n=TOP_N):
    # Each "document" is a role's skill list; a skill is one token (multi-word safe)
    tfidf = TfidfVectorizer(analyzer=lambda skills: skills)
    role_matrix = tfidf.fit_transform(role_skills)          # role vectors
    user_vec = tfidf.transform([user_skills])               # user vector, same vocabulary
    scores = cosine_similarity(user_vec, role_matrix).ravel()      # step 2: scoring
    ranked = sorted(zip(roles, scores, role_skills),
                    key=lambda t: t[1], reverse=True)              # step 3: sorting
    return [r for r in ranked if r[1] > 0][:top_n]                 # step 4: filtering


def get_skills(vocab):
    print(f"Enter at least {MIN_INPUTS} skills you have, one per line (blank line to finish).")
    print("Examples:", ", ".join(sorted(vocab)[:8]), "...")
    raw = []
    while True:
        line = input(f"Skill {len(raw) + 1}: ").strip()
        if not line:
            if len(raw) >= MIN_INPUTS:
                return raw
            print(f"  Please give at least {MIN_INPUTS} skills.")
            continue
        raw.append(line)


def main():
    roles, role_skills = load_roles()
    vocab = {s for sk in role_skills for s in sk}
    raw = sys.argv[1:] or get_skills(vocab)

    skills, unknown = normalise(raw, vocab)
    if unknown:
        print(f"Not in our skill vocabulary (ignored): {', '.join(unknown)}")
    if not skills:  # user cold start -> trending fallback
        print("\nNo recognised skills, so here are the roles with the broadest skill sets:")
        top = sorted(zip(roles, role_skills), key=lambda t: -len(set(t[1])))[:TOP_N]
        for i, (r, sk) in enumerate(top, 1):
            print(f"{i}. {r} - {', '.join(sk)}")
        return

    results = recommend(skills, roles, role_skills)
    print(f"\nYour profile: {', '.join(skills)}\n\nTop {TOP_N} career paths:")
    if not results:
        print("No matching roles found.")
    for i, (role, score, sk) in enumerate(results, 1):
        have = [s for s in sk if s in skills]
        need = [s for s in sk if s not in skills]
        print(f"{i}. {role}  - {score:.0%} match")
        print(f"     you have: {', '.join(have) or '-'}")
        print(f"     to learn: {', '.join(need) or '-'}")


if __name__ == "__main__":
    main()

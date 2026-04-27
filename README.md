# AI Job Market Intelligence Agent

A RAG-powered job market intelligence tool that analyzes 752+ LinkedIn job postings across Data Analyst, Data Scientist, Business Analyst, Analytics Engineer, and BI Analyst roles.

---

## Phase 1: Data Collection (Web Scraping)

Scraped 752 job postings from LinkedIn using **Apify's LinkedIn Jobs Scraper**. Ran 5 search queries targeting different roles across the United States:

| Job Category | Postings |
|-------------|----------|
| Data Analyst | 161 |
| Data Scientist | 156 |
| Analytics Engineer | 154 |
| Business Analyst | 143 |
| BI Analyst | 138 |

Each posting includes job title, company, location, full description text, seniority level, employment type, industry, and company details — 51 raw fields per posting.

---

## Phase 2: NLP Extraction (Regex + LLM Validation)

Built a regex-based extraction pipeline to parse unstructured job descriptions into structured data. Extracted:

- **Technical Skills** — 120+ skills across 10 categories (Programming, Visualization, Databases, Cloud, ML/AI, Statistical Methods, etc.)
- **Experience Requirements** — min/max years using patterns like "3+ years", "2-5 years of experience"
- **Education Levels** — all degree levels mentioned (Bachelor's, Master's, PhD)
- **Salary Ranges** — parsed from description text (patterns like "$90k-$120k", "$150,000 - $175,000")
- **Work Model** — Remote, Hybrid, On-site classification

Validated regex extraction against 18 LLM-extracted samples (Google Gemini) to benchmark accuracy.

**Results:**
- Avg 7.0 skills extracted per posting
- Experience found in 56% of postings
- Salary found in 24% of postings
- Education found in 35% of postings

---

## Phase 3: Visualization & Analysis (Plotly Dashboard)

Built interactive Plotly charts revealing job market insights:

- **Skill Demand Heatmap** — skills vs job categories showing which skills matter most for each role
- **Top 20 Skills Bar Chart** — SQL (68%), Python (52%), Tableau (30%) lead the market
- **Work Model Distribution** — Hybrid (31%), Remote (30%), On-site (25%)
- **Salary Box Plots** — salary ranges by job category
- **Education Requirements** — Bachelor's most common, followed by Master's and PhD
- **Experience Histogram** — median 3 years minimum required

### Key Insights
- Data Scientists need **Python** (86%) and **Machine Learning** (67%)
- BI Analysts need **Power BI** (53%) and **Tableau** (54%)
- Analytics Engineers lead in **ETL** (55%) and **Snowflake** (36%)
- Business Analysts have lowest technical skill requirements overall

---

## Phase 4: RAG Chatbot (Embeddings + FAISS + LLM)

Built a Retrieval-Augmented Generation chatbot that answers natural language questions using the job posting database.

### Architecture

**Job-related query path:**

`User Question` → `Keyword Router` → `Sentence-Transformer (all-MiniLM-L6-v2)` → `FAISS Vector Search (top 5 postings)` → `Gemini LLM generates grounded answer`

**General query path:**

`User Question` → `Keyword Router` → `Gemini LLM responds directly (no retrieval)`

### Smart Routing
Added a keyword-based classifier that routes queries before hitting the LLM:
- Job-related questions → RAG pipeline (embedding → FAISS → LLM with context)
- General questions (greetings, date, casual chat) → direct LLM response without retrieval

This prevents hallucination on non-job queries and saves API calls.

### Example Queries
- "What skills do I need for a data scientist role in fintech?"
- "What is the average salary for business intelligence analysts?"
- "Which skills are most common for entry level data analyst roles?"

---

## Phase 5: Streamlit Deployment

Wrapped everything into a Streamlit web app with two tabs:

- **📊 Dashboard** — KPI metrics, all Plotly visualizations, interactive filters
- **🤖 Chat with Data** — conversational RAG chatbot with persistent chat history

---

## Tech Stack

| Component | Technology |
|-----------|-----------|
| Data Collection | Apify (LinkedIn Jobs Scraper) |
| NLP Extraction | Python, Regex, Pandas |
| Embeddings | Sentence-Transformers (all-MiniLM-L6-v2) |
| Vector Store | FAISS |
| LLM | Google Gemini 2.5 Flash |
| Visualization | Plotly |
| Frontend | Streamlit |

---

## Setup

1. Clone the repo
```bash
git clone https://github.com/YOUR_USERNAME/AI-Job-Market-Intelligence-Agent.git
cd AI-Job-Market-Intelligence-Agent
```

2. Install dependencies
```bash
pip install -r requirements.txt
```

3. Run the app
```bash
streamlit run app.py
```

4. For the chatbot, enter your free Gemini API key (get one at [aistudio.google.com](https://aistudio.google.com))

---

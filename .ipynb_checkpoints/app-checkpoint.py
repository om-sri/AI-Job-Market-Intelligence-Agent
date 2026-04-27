import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import numpy as np
import faiss
import re
from collections import Counter
from sentence_transformers import SentenceTransformer
from google import genai

# Color palette - consistent across all charts
PRIMARY = '#005F6B'
SECONDARY = '#008C9E'
ACCENT = '#E85A4F'
PALETTE = ['#005F6B', '#008C9E', '#E85A4F', '#F2A365', '#00B4CC']
HEATMAP_SCALE = [[0, '#E0F7FA'], [0.5, '#008C9E'], [1, '#005F6B']]

# Page config
st.set_page_config(page_title="AI Job Market Intelligence", layout="wide")

# Custom CSS
st.markdown("""
<style>
    .stMetric {
        background-color: #E0F7FA;
        padding: 15px;
        border-radius: 10px;
        border-left: 5px solid #005F6B;
    }
    h1 { color: #005F6B; }
    h2 { color: #008C9E; }
    h3 { color: #008C9E; }
</style>
""", unsafe_allow_html=True)

st.title("AI Job Market Intelligence Agent")
st.caption("Analyzing 752 LinkedIn job postings across Data Analyst, Data Scientist, Business Analyst, Analytics Engineer, and BI Analyst roles")

# Load data
@st.cache_data
def load_data():
    df = pd.read_csv('linkedin_jobs_enriched.csv')
    df['extracted_skills'] = df['extracted_skills_str'].apply(lambda x: str(x).split(', ') if pd.notna(x) else [])
    df['education'] = df['education_str'].apply(lambda x: str(x).split(', ') if pd.notna(x) else [])
    df['job_category'] = df['inputUrl'].apply(lambda x: x.split('keywords=')[1].split('&')[0].replace('%20', ' ') if 'keywords=' in str(x) else 'Other')
    return df

df = load_data()

# Tabs
tab1, tab2 = st.tabs(["Dashboard", "Chat with Data"])

# ============ TAB 1: DASHBOARD ============
with tab1:
    st.header("Job Market Overview")
    
    # Top metrics
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Postings", len(df))
    col2.metric("Avg Skills/Posting", f"{df['skill_count'].mean():.1f}")
    
    all_skills_count = Counter()
    for skills in df['extracted_skills']:
        all_skills_count.update(skills)
    top_skill = all_skills_count.most_common(1)[0]
    col3.metric("Top Skill", top_skill[0])
    
    col4.metric("Unique Companies", df['companyName'].nunique())
    
    
    st.divider()
    
    # Row 1: Top skills + Heatmap
    col_left, col_right = st.columns(2)
    
    with col_left:
        st.subheader("Top 20 In-Demand Skills")
        all_skills = []
        for skills in df['extracted_skills']:
            all_skills.extend(skills)
        skill_counts = Counter(all_skills)
        top_20 = pd.DataFrame(skill_counts.most_common(20), columns=['Skill', 'Count'])
        top_20['Percentage'] = (top_20['Count'] / len(df) * 100).round(1)
        
        fig = px.bar(top_20, x='Percentage', y='Skill', orientation='h',
                     text='Percentage')
        fig.update_layout(
            yaxis=dict(autorange='reversed'), 
            height=500, 
            showlegend=False,
            plot_bgcolor='white',
            font=dict(size=12)
        )
        fig.update_traces(
            texttemplate='%{text}%', 
            textposition='outside',
            marker_color=ACCENT
        )
        st.plotly_chart(fig, use_container_width=True)
    
    with col_right:
        st.subheader("Skill Demand Heatmap by Job Category")
        top_15_skills = [s[0] for s in skill_counts.most_common(15)]
        
        heatmap_data = []
        for skill in top_15_skills:
            row = []
            for cat in df['job_category'].unique():
                subset = df[df['job_category'] == cat]
                count = subset['extracted_skills'].apply(lambda x: skill in x).sum()
                pct = round(count / len(subset) * 100, 1)
                row.append(pct)
            heatmap_data.append(row)
        
        heatmap_df = pd.DataFrame(heatmap_data, index=top_15_skills, columns=df['job_category'].unique())
        
        fig = px.imshow(heatmap_df, text_auto=True, 
                        color_continuous_scale=HEATMAP_SCALE,
                        labels=dict(x='Job Category', y='Skill', color='%'))
        fig.update_layout(height=500, font=dict(size=12))
        st.plotly_chart(fig, use_container_width=True)
    
    st.divider()
    
    # Row 2: Work model + Education + Experience
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.subheader("Work Model Distribution")
        fig = px.pie(df, names='work_model', hole=0.4,
                     color_discrete_sequence=PALETTE)
        fig.update_layout(height=400, font=dict(size=12))
        fig.update_traces(textinfo='percent+label', textfont_size=12)
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        st.subheader("Education Requirements")
        all_edu = []
        for edu_list in df['education']:
            all_edu.extend(edu_list)
        edu_counts = pd.DataFrame(Counter(all_edu).most_common(), columns=['Degree', 'Count'])
        fig = px.bar(edu_counts, x='Degree', y='Count', text='Count')
        fig.update_layout(height=400, plot_bgcolor='white', font=dict(size=12))
        fig.update_traces(marker_color=ACCENT, textposition='outside')
        st.plotly_chart(fig, use_container_width=True)
    
    with col3:
        st.subheader("Experience Required (Years)")
        exp_df = df[df['exp_min'].notna()]
        fig = px.histogram(exp_df, x='exp_min', nbins=15,
                          labels={'exp_min': 'Min Years'})
        fig.update_layout(height=400, plot_bgcolor='white', font=dict(size=12))
        fig.update_traces(marker_color=ACCENT)
        st.plotly_chart(fig, use_container_width=True)
    
    st.divider()
    
    # Row 3: Salary
    st.subheader("Salary Ranges by Job Category")
    salary_df = df[df['salary_min'].notna()].copy()
    if len(salary_df) > 0:
        fig = px.box(salary_df, x='job_category', y='salary_min',
                     color='job_category',
                     color_discrete_sequence=PALETTE,
                     labels={'salary_min': 'Salary (USD)', 'job_category': 'Job Category'})
        fig.update_layout(height=400, showlegend=False, plot_bgcolor='white', font=dict(size=12))
        st.plotly_chart(fig, use_container_width=True)

# ============ TAB 2: CHATBOT ============
with tab2:
    st.header("Ask Questions About the Job Market")
    st.caption("Powered by RAG - retrieves relevant job postings and generates answers using AI")
    
    @st.cache_resource
    def setup_rag():
        embed_model = SentenceTransformer('all-MiniLM-L6-v2')
        
        documents = []
        for _, row in df.iterrows():
            doc = f"""Title: {row['title']}
Company: {row['companyName']}
Location: {row['location']}
Seniority: {row.get('seniorityLevel', 'N/A')}
Skills: {row.get('extracted_skills_str', '')}
Education: {row.get('education_str', 'N/A')}
Experience: {row.get('exp_min', 'N/A')}-{row.get('exp_max', 'N/A')} years
Work Model: {row.get('work_model', 'N/A')}
Salary: {row.get('salary_min', 'N/A')}-{row.get('salary_max', 'N/A')}
Description: {str(row['descriptionText'])[:1000]}"""
            documents.append(doc)
        
        embeddings = embed_model.encode(documents, show_progress_bar=True)
        
        dimension = embeddings.shape[1]
        index = faiss.IndexFlatL2(dimension)
        index.add(np.array(embeddings).astype('float32'))
        
        return embed_model, index, documents
    
    embed_model, faiss_index, documents = setup_rag()
    
    def needs_job_search(question):
        job_keywords = ['skill', 'salary', 'job', 'role', 'hire', 'data analyst', 
                        'data scientist', 'business analyst', 'analytics', 'remote',
                        'hybrid', 'experience', 'education', 'degree', 'company',
                        'industry', 'python', 'sql', 'tableau', 'power bi',
                        'entry level', 'senior', 'junior', 'co-op', 'intern',
                        'pay', 'compensation', 'requirement', 'qualification',
                        'demand', 'trend', 'market', 'posting', 'fintech',
                        'healthcare', 'tech', 'tool', 'certif']
        question_lower = question.lower()
        return any(kw in question_lower for kw in job_keywords)
    
    api_key = st.text_input("Enter your Gemini API Key:", type="password")
    
    if api_key:
        client = genai.Client(api_key=api_key)
        
        # Initialize chat history
        if "messages" not in st.session_state:
            st.session_state.messages = []
        
        # Display chat history
        for msg in st.session_state.messages:
            with st.chat_message(msg["role"]):
                st.write(msg["content"])
                if msg.get("source") == "rag" and msg.get("postings"):
                    with st.expander("📄 Retrieved Job Postings"):
                        for p in msg["postings"]:
                            st.write(p)
        
        # Chat input
        question = st.chat_input("Ask about the job market...")
        
        if question:
            # Show user message
            with st.chat_message("user"):
                st.write(question)
            st.session_state.messages.append({"role": "user", "content": question})
            
            # Generate response
            with st.chat_message("assistant"):
                with st.spinner("Thinking..."):
                    if needs_job_search(question):
                        query_embedding = embed_model.encode([question])
                        distances, indices = faiss_index.search(np.array(query_embedding).astype('float32'), 5)
                        context = "\n\n---\n\n".join([documents[idx] for idx in indices[0]])
                        
                        prompt = f"""You are a Job Market Intelligence Assistant. Answer based ONLY on this job posting data. Be specific with numbers and skills.

Job Posting Data:
{context}

Question: {question}

Answer:"""
                        source = "rag"
                        postings = [f"**{i+1}. {df.iloc[idx]['title']}** at {df.iloc[idx]['companyName']} — {df.iloc[idx]['location']}" for i, idx in enumerate(indices[0])]
                    else:
                        prompt = f"""You are a Job Market Intelligence Assistant. The user asked a general question not related to job market data. Respond briefly and naturally.

Question: {question}

Answer:"""
                        source = "general"
                        postings = []
                    
                    try:
                        response = client.models.generate_content(
                            model="gemini-2.5-flash",
                            contents=prompt
                        )
                        answer = response.text
                        st.write(answer)
                        
                        if source == "rag" and postings:
                            st.caption("Answer based on retrieved job postings")
                            with st.expander("📄 Retrieved Job Postings"):
                                for p in postings:
                                    st.write(p)
                        else:
                            st.caption("")
                        
                        st.session_state.messages.append({
                            "role": "assistant", 
                            "content": answer,
                            "source": source,
                            "postings": postings
                        })
                    except Exception as e:
                        st.error(f"Error: {e}")
    else:
        st.info("Enter your Gemini API key above to start chatting. Get one free at aistudio.google.com")
import streamlit as st
from dotenv import load_dotenv
from typing import List, Optional
from pydantic import BaseModel
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import PydanticOutputParser
from langchain_mistralai import ChatMistralAI

# --- CONFIG & STYLING ---
st.set_page_config(page_title="CinemExtract AI", page_icon="🎬", layout="wide")
load_dotenv()

# Custom CSS with explicit Text Colors
st.markdown(
    """
    <style>
    /* Main Background */
    .main { background-color: #f5f7f9; }
    
    /* Titles and Headers */
    h1, h2, h3, p, span, label { color: #ffffff !important; }

    /* The Movie Card Container */
    .movie-card { 
        background-color: #ffffff; 
        padding: 2rem; 
        border-radius: 15px; 
        border-left: 8px solid #ff4b4b;
        box-shadow: 0 4px 12px rgba(0,0,0,0.1);
        color: #1f1f1f !important; /* Forces black text inside the card */
    }
    
    /* Sub-text inside the card */
    .movie-card p {
        color: #333333 !important;
        font-size: 1.1rem;
        line-height: 1.6;
    }

    /* Metric Styling */
    [data-testid="stMetricValue"] { color: #ff4b4b !important; }

    .movie-card h2 span{
    color: black !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# --- BACKEND LOGIC ---
class Movie(BaseModel):
    title: str
    release_year: Optional[int]
    genre: List[str]
    director: Optional[str]
    cast: List[str]
    rating: Optional[float]
    summary: str


def extract_movie_info(paragraph):
    try:
        model = ChatMistralAI(model="mistral-small-2506")
        parser = PydanticOutputParser(pydantic_object=Movie)
        prompt = ChatPromptTemplate.from_messages(
            [
                (
                    "system",
                    "Extract movie information from the paragraph. \n{format_instructions}",
                ),
                ("human", "{paragraph}"),
            ]
        )
        final_prompt = prompt.invoke(
            {
                "paragraph": paragraph,
                "format_instructions": parser.get_format_instructions(),
            }
        )
        response = model.invoke(final_prompt)
        return parser.parse(response.content)
    except Exception as e:
        st.error(f"Extraction Error: {e}")
        return None


# --- UI LAYOUT ---
st.title("🎬 CinemExtract AI")
st.markdown("##### Transform raw text into structured movie insights.")

col1, col2 = st.columns([1, 1], gap="large")

with col1:
    st.subheader("📝 Input")
    text_input = st.text_area(
        "Paste movie text here:",
        placeholder="E.g., Christopher Nolan's 2010 masterpiece Inception...",
        height=300,
    )
    extract_btn = st.button("Extract Data", type="primary", use_container_width=True)

with col2:
    st.subheader("📊 Extracted Results")

    if extract_btn and text_input:
        with st.spinner("Processing with Mistral AI..."):
            movie_data = extract_movie_info(text_input)

            if movie_data:
                # Top Row Metrics
                m1, m2, m3 = st.columns(3)
                m1.metric("Year", movie_data.release_year or "N/A")
                m2.metric(
                    "Rating", f"⭐ {movie_data.rating}" if movie_data.rating else "N/A"
                )
                m3.metric("Genre Count", len(movie_data.genre))

                # Movie Card with Black Text
                st.markdown(
                    f"""
                <div class="movie-card">
                    <h2 style='margin-top:0; color: black !important;'>{movie_data.title.upper()} </h2>
                    <p><strong>🎬 Director:</strong> {movie_data.director or 'Unknown'}</p>
                    <p><strong>🎭 Cast:</strong> {', '.join(movie_data.cast)}</p>
                    <p><strong>🏷️ Genres:</strong> {', '.join(movie_data.genre)}</p>
                    <hr style='border: 0.5px solid #eee;'>
                    <p style='font-style: italic; color: #555;'>{movie_data.summary}</p>
                </div>
                """,
                    unsafe_allow_html=True,
                )

                with st.expander("View Raw JSON Output"):
                    st.json(movie_data.dict())
    else:
        st.write("Results will appear here once you click extract.")

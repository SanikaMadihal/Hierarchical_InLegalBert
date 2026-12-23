import streamlit as st
import streamlit.components.v1 as components
import requests
import pandas as pd
import PyPDF2
import docx
import os

# Set page config
st.set_page_config(
    page_title="Legal Judgment AI",
    layout="centered"
)

# Initialize session state variables
if "prediction_data" not in st.session_state:
    st.session_state.prediction_data = None
if "last_text" not in st.session_state:
    st.session_state.last_text = ""

# API Endpoint
# Default to localhost:8000, but allow Docker to override it 
API_URL = os.getenv("FASTAPI_URL", "http://localhost:8000/predict")

# Header
st.title("Legal Judgment Predictor")
st.markdown("""
This application uses **Hierarchical InLegalBERT** to analyze legal documents 
and predict the likely outcome (ACCEPT or REJECT). 

*Paste the text of a legal document or appeal below.*
""")

tab1, tab2 = st.tabs(["Single Document", "Batch Processing"])

with tab1:
    st.markdown("### Process a Single Document")
    
    uploaded_file = st.file_uploader("Upload a .txt, .pdf, or .docx file (Optional)", type=["txt", "pdf", "docx"])
    
    extracted_text = ""
    if uploaded_file is not None:
        if uploaded_file.name.endswith(".txt"):
            extracted_text = uploaded_file.getvalue().decode("utf-8")
        elif uploaded_file.name.endswith(".pdf"):
            try:
                pdf_reader = PyPDF2.PdfReader(uploaded_file)
                extracted_text = "\n".join(page.extract_text() for page in pdf_reader.pages if page.extract_text())
            except Exception as e:
                st.error(f"Failed to read PDF: {e}")
        elif uploaded_file.name.endswith(".docx"):
            try:
                doc = docx.Document(uploaded_file)
                extracted_text = "\n".join([paragraph.text for paragraph in doc.paragraphs])
            except Exception as e:
                st.error(f"Failed to read Word Document: {e}")
                
    # Input
    user_text = st.text_area("Legal Document Text", value=extracted_text, height=300, 
                             placeholder="Enter the contents of the legal case or appeal here...")

    # Detect changes in text area to clear old predictions
    if st.session_state.last_text != "" and st.session_state.last_text != user_text:
        st.session_state.prediction_data = None
        st.session_state.last_text = user_text

    # Button
    if st.button("Predict Outcome", type="primary", icon=":material/gavel:"):
        if not user_text.strip():
            st.warning("Please enter some text before predicting.")
        else:
            with st.spinner("Analyzing document..."):
                try:
                    # Send request to FastAPI backend
                    response = requests.post(API_URL, json={"text": user_text})
                    
                    if response.status_code == 200:
                        # Save to memory instead of rendering immediately
                        st.session_state.prediction_data = response.json()
                        st.session_state.last_text = user_text
                    else:
                        st.error(f"Error from server: {response.status_code}")
                        st.json(response.json())
                        st.session_state.prediction_data = None
                        
                except requests.exceptions.ConnectionError:
                    st.error("Cannot connect to the backend server. Is FastAPI running on port 8000?")
                except Exception as e:
                    st.error(f"An unexpected error occurred: {e}")

    # If we have data in memory, render the dashboard
    if st.session_state.prediction_data:
        data = st.session_state.prediction_data
        
        # Dashboard Layout
        st.divider()
        st.subheader("Prediction Results")
        
        # Columns for metrics
        col1, col2, col3, col4 = st.columns(4)
        
        # Extract variables
        pred_color = "green" if data["prediction"] == "ACCEPT" else "red"
        status_color = "green" if data["status"] == "High Confidence" else "orange"
        confidence_pct = data["confidence"] * 100
        inf_time = data.get("inference_time_ms", 0.0)
        
        # Unified inline styling to guarantee perfectly symmetrical alignment
        label_style = "font-size: 14px; margin-bottom: 0px; color: #a9a9b3; font-weight: 600;"
        val_style = "font-size: 36px; font-weight: 700; margin-top: -5px; line-height: 1.2;"
        
        with col1:
            st.markdown(f"<p style='{label_style}'>Outcome</p><p style='{val_style} color: {pred_color};'>{data['prediction']}</p>", unsafe_allow_html=True)
        
        with col2:
            st.markdown(f"<p style='{label_style}'>Confidence</p><p style='{val_style}'>{confidence_pct:.2f}%</p>", unsafe_allow_html=True)
            
        with col3:
            # We use a slightly smaller font size for 'High Confidence' since it's a longer string
            status_font = "24px" if len(data["status"]) > 10 else "36px"
            st.markdown(f"<p style='{label_style}'>Status</p><p style='{val_style} font-size: {status_font}; color: {status_color}; margin-top: 5px;'>{data['status']}</p>", unsafe_allow_html=True)

        with col4:
            st.markdown(f"<p style='{label_style}'>Inference Time</p><p style='{val_style}'>{inf_time} ms</p>", unsafe_allow_html=True)
            
        # Progress bar for visual confidence
        st.progress(data["confidence"], text="Confidence Level")
        
        # LIME Explainability integration
        st.divider()
        with st.expander("Show Detailed Model Explanation (LIME)", icon=":material/troubleshoot:"):
            st.markdown("Generating an explanation takes a few extra seconds. The model will highlight which words in the document influenced the prediction.")
            if st.button("Generate Explanation", icon=":material/search:"):
                with st.spinner("Perturbing text to find feature importance... This may take up to 10 seconds."):
                    try:
                        exp_response = requests.post(
                            API_URL.replace("/predict", "/explain"), 
                            json={"text": user_text}
                        )
                        if exp_response.status_code == 200:
                            exp_data = exp_response.json()
                            safe_html = f"<div style='background-color: white; color: black; padding: 15px; border-radius: 8px;'>{exp_data['html_explanation']}</div>"
                            components.html(safe_html, height=400, scrolling=True)
                        else:
                            st.error(f"Error generating explanation: {exp_response.status_code}")
                    except Exception as e:
                        st.error(f"Failed to generate explanation: {e}")

with tab2:
    st.markdown("### Batch Process a CSV")
    st.markdown("Upload a CSV file containing a column named **`text`**. The system will process all rows and provide a downloadable CSV with the predictions.")
    
    csv_file = st.file_uploader("Upload CSV", type=["csv"])
    
    if csv_file is not None:
        try:
            df = pd.read_csv(csv_file)
            if "text" not in df.columns:
                st.error("The uploaded CSV must contain a column named `text`.")
            else:
                st.info(f"Loaded {len(df)} rows.")
                st.dataframe(df.head(3))
                
                if st.button("Run Batch Prediction", type="primary", icon=":material/dynamic_feed:"):
                    with st.spinner(f"Processing {len(df)} documents... This may take a while."):
                        texts = df["text"].fillna("").astype(str).tolist()
                        
                        try:
                            # Using predict_batch endpoint
                            res = requests.post(
                                API_URL.replace("/predict", "/predict_batch"), 
                                json={"texts": texts}
                            )
                            if res.status_code == 200:
                                batch_data = res.json()["results"]
                                
                                df["prediction"] = [item["prediction"] for item in batch_data]
                                df["confidence"] = [item["confidence"] for item in batch_data]
                                df["status"] = [item["status"] for item in batch_data]
                                
                                st.success("Batch processing complete!")
                                st.dataframe(df.head(10))
                                
                                csv_output = df.to_csv(index=False).encode('utf-8')
                                st.download_button(
                                    label="Download Results as CSV",
                                    data=csv_output,
                                    file_name="batch_predictions.csv",
                                    mime="text/csv",
                                    icon=":material/download:"
                                )
                            else:
                                st.error(f"Error from server: {res.status_code}")
                        except Exception as e:
                            st.error(f"Failed to process batch: {e}")
        except Exception as e:
            st.error(f"Failed to read CSV: {e}")

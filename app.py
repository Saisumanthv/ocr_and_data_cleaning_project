import streamlit as st
import easyocr
from PIL import Image
import numpy as np
import json
import os
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

# Check if google-generativeai is installed
try:
    import google.generativeai as genai
    GEMINI_AVAILABLE = True
except ImportError:
    GEMINI_AVAILABLE = False

def main():
    st.title("Medical Prescription OCR & Structuring App")
    
    # Check if google-generativeai is installed
    if not GEMINI_AVAILABLE:
        st.error("❌ Missing Required Package")
        st.markdown("""
        The `google-generativeai` package is not installed. Please install it by running:
        
        ```bash
        pip install google-generativeai
        ```
        
        Or install all requirements at once:
        
        ```bash
        pip install -r requirements.txt
        ```
        
        After installation, restart your Streamlit app.
        """)
        return
    
    # Get API key from environment variable
    api_key = os.getenv("GEMINI_API_KEY")
    
    if not api_key:
        st.error("❌ Gemini API Key Not Found")
        st.markdown("""
        ### Setup Instructions:
        
        1. Create a `.env` file in the same directory as this script
        2. Add your Gemini API key to the file:
        
        ```
        GEMINI_API_KEY=your_api_key_here
        ```
        
        3. Save the file and restart the Streamlit app
        
        ### How to get a Gemini API key:
        1. Visit [Google AI Studio](https://makersuite.google.com/app/apikey)
        2. Sign in with your Google account
        3. Click "Get API Key" or "Create API Key"
        4. Copy the key (it looks like: `AIzaSyC...`)
        
        The Gemini API is **free** for testing and development!
        """)
        return
    
    # File uploader for image
    uploaded_image = st.file_uploader("Upload a prescription image", type=["jpg", "jpeg", "png"])
    
    if uploaded_image is not None:
        # Display uploaded image
        image = Image.open(uploaded_image)
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("Uploaded Image")
            st.image(image, caption="Prescription Image", use_column_width=True)
        
        # Convert to numpy array for EasyOCR
        image_np = np.array(image)
        
        # Initialize EasyOCR reader (English language, GPU optional)
        with st.spinner("Extracting text from image..."):
            try:
                reader = easyocr.Reader(['en'], gpu=False)
                result = reader.readtext(image_np)
                
                # Join extracted text
                extracted_text = "\n".join([text[1] for text in result])
                
                if not extracted_text.strip():
                    st.error("No text detected in the image. Please upload a clearer image.")
                    return
                
            except Exception as e:
                st.error(f"Error during OCR: {str(e)}")
                return
        
        # Display extracted text in an expander
        with st.expander("📄 View Extracted Text", expanded=False):
            st.text_area("Raw OCR Text", extracted_text, height=200)
        
        # Process with Gemini
        with col2:
            st.subheader("Structured Output")
            
            with st.spinner("Processing with Gemini AI..."):
                try:
                    # Configure Gemini
                    genai.configure(api_key=api_key)
                    model = genai.GenerativeModel('gemini-2.5-flash')
                    
                    # System prompt for structured extraction
                    system_prompt = """Convert the extracted text from a medical prescription into a clean, structured JSON format.

Extract the following information:
- Patient name
- Doctor name
- Medicines (with name, dosage, and frequency)

Return ONLY valid JSON in this exact format:
{
  "patient_name": "",
  "doctor_name": "",
  "medicines": [
    {"name": "", "dosage": "", "frequency": ""}
  ]
}

If any field is not found, use an empty string. Ensure the JSON is properly formatted."""

                    # Combine prompt with extracted text
                    full_prompt = f"{system_prompt}\n\nExtracted Text:\n{extracted_text}"
                    
                    # Generate response
                    response = model.generate_content(full_prompt)
                    response_text = response.text.strip()
                    
                    # Clean up response (remove markdown code blocks if present)
                    if response_text.startswith("```"):
                        response_text = response_text.split("```")[1]
                        if response_text.startswith("json"):
                            response_text = response_text[4:]
                        response_text = response_text.strip()
                    
                    # Parse JSON
                    structured_data = json.loads(response_text)
                    
                    # Display structured data
                    st.success("✅ Successfully extracted structured data!")
                    
                    # Display in a nice format
                    st.markdown("### 👤 Patient Information")
                    st.write(f"**Patient Name:** {structured_data.get('patient_name', 'N/A')}")
                    st.write(f"**Doctor Name:** {structured_data.get('doctor_name', 'N/A')}")
                    
                    st.markdown("### 💊 Prescribed Medicines")
                    medicines = structured_data.get('medicines', [])
                    
                    if medicines:
                        for idx, medicine in enumerate(medicines, 1):
                            with st.container():
                                st.markdown(f"**Medicine {idx}:**")
                                col_a, col_b, col_c = st.columns(3)
                                with col_a:
                                    st.write(f"**Name:** {medicine.get('name', 'N/A')}")
                                with col_b:
                                    st.write(f"**Dosage:** {medicine.get('dosage', 'N/A')}")
                                with col_c:
                                    st.write(f"**Frequency:** {medicine.get('frequency', 'N/A')}")
                                st.divider()
                    else:
                        st.info("No medicines found in the prescription")
                    
                    # Show raw JSON in expander
                    with st.expander("🔍 View Raw JSON", expanded=False):
                        st.json(structured_data)
                    
                    # Download button for JSON
                    json_str = json.dumps(structured_data, indent=2)
                    st.download_button(
                        label="📥 Download JSON",
                        data=json_str,
                        file_name="prescription_data.json",
                        mime="application/json"
                    )
                    
                except json.JSONDecodeError as e:
                    st.error(f"Error parsing JSON response: {str(e)}")
                    st.write("Raw response from Gemini:")
                    st.code(response_text)
                    
                except Exception as e:
                    st.error(f"Error processing with Gemini: {str(e)}")
                    if "API_KEY_INVALID" in str(e) or "invalid API key" in str(e).lower():
                        st.warning("⚠️ Invalid API key. Please check your Gemini API key in the .env file.")
                    elif "quota" in str(e).lower():
                        st.warning("⚠️ API quota exceeded. Please try again later or check your API limits.")

if __name__ == "__main__":
    main()
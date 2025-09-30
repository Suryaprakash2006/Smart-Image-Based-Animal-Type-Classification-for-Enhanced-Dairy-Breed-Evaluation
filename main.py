import streamlit as st
import os
import pandas as pd
from PIL import Image
import matplotlib.pyplot as plt
from datetime import datetime
from reportlab.lib.pagesizes import A4
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Image as RLImage
from reportlab.lib.styles import getSampleStyleSheet

# ------------------- Setup -------------------
SAVE_DIR = "saved_results"
os.makedirs(SAVE_DIR, exist_ok=True)

# ------------------- PDF Generator -------------------
def generate_pdf(features, img_path, pdf_path):
    doc = SimpleDocTemplate(pdf_path, pagesize=A4)
    story = []
    styles = getSampleStyleSheet()

    story.append(Paragraph("🐄 Animal Body Measurement Report", styles["Title"]))
    story.append(Spacer(1, 20))

    # Image
    if img_path:
        story.append(RLImage(img_path, width=300, height=200))
        story.append(Spacer(1, 20))

    # Features
    story.append(Paragraph("<b>Extracted Measurements:</b>", styles["Heading2"]))
    for key, val in features.items():
        story.append(Paragraph(f"{key}: {val}", styles["Normal"]))

    doc.build(story)

# ------------------- Dummy Feature Extraction -------------------
def extract_features(image_path):
    # In production: ML/DL pose estimation
    # Here: dummy random values for demo
    return {
        "Body Length (cm)": round(61.2, 2),
        "Height at Withers (cm)": round(36.3, 2),
        "Chest Width (cm)": round(29.4, 2),
        "Rump Angle (°)": 90,
        "Aspect Ratio": 1.69,
        "ATC Score": 0.42,
    }

# ------------------- UI -------------------
st.set_page_config(page_title="Animal Body Measurement", layout="wide")
st.title("🐄 Animal Body Measurement & Classification")

page = st.sidebar.radio("Navigate", ["Upload & Classify", "Saved Results"])

# ------------------- Upload & Classify -------------------
if page == "Upload & Classify":
    st.subheader("📤 Upload Image")

    st.markdown("""
    👉 **Instructions for best results**:  
    - Upload a **side-view image** of the animal (cow or buffalo).  
    - Ensure the **entire body** is visible from nose to tail.  
    - Avoid images with heavy shadows, obstacles, or other animals.  
    - Preferred background: **plain or farm environment**.  
    """)

    uploaded_file = st.file_uploader("Upload an animal side-view image", type=["jpg", "jpeg", "png"])

    if uploaded_file:
        img = Image.open(uploaded_file)
        img_path = os.path.join(SAVE_DIR, "temp.jpg")
        img.save(img_path)

        st.image(img, caption="Uploaded Image", use_container_width=True)

        # Extract features
        features = extract_features(img_path)

        if features:
            st.subheader("📊 Extracted Features")

            # Show results in metrics format
            cols = st.columns(2)
            with cols[0]:
                st.metric("Body Length", f"{features['Body Length (cm)']} cm")
                st.metric("Height at Withers", f"{features['Height at Withers (cm)']} cm")
                st.metric("Chest Width", f"{features['Chest Width (cm)']} cm")
            with cols[1]:
                st.metric("Rump Angle", f"{features['Rump Angle (°)']} °")
                st.metric("Aspect Ratio", features['Aspect Ratio'])
                st.metric("ATC Score", features['ATC Score'])

            # Interpretation
            score = features['ATC Score']
            if score < 1:
                st.warning("ATC Score: Below Average ⚠️")
            elif score < 2:
                st.info("ATC Score: Average ✅")
            else:
                st.success("ATC Score: Elite 🏆")

            # Chart
            st.subheader("📈 Feature Comparison")
            fig, ax = plt.subplots()
            ax.bar(["Body Length", "Height", "Chest Width"],
                   [features["Body Length (cm)"], features["Height at Withers (cm)"], features["Chest Width (cm)"]])
            ax.set_ylabel("cm")
            st.pyplot(fig)

            # PDF Download
            if st.button("📄 Download PDF Report"):
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                pdf_filename = f"report_{timestamp}.pdf"
                generate_pdf(features, img_path, pdf_filename)
                with open(pdf_filename, "rb") as f:
                    st.download_button("⬇️ Download PDF", f, file_name=pdf_filename)

            # Save result
            if st.button("💾 Save Result"):
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                pdf_filename = os.path.join(SAVE_DIR, f"result_{timestamp}.pdf")
                img_copy = os.path.join(SAVE_DIR, f"result_{timestamp}.jpg")

                generate_pdf(features, img_path, pdf_filename)
                Image.open(img_path).save(img_copy)

                csv_file = os.path.join(SAVE_DIR, "results.csv")
                df = pd.DataFrame([{"Timestamp": timestamp, "Image": img_copy, **features}])
                if os.path.exists(csv_file):
                    old_df = pd.read_csv(csv_file)
                    df = pd.concat([old_df, df], ignore_index=True)
                df.to_csv(csv_file, index=False)

                st.success("✅ Result saved successfully!")

# ------------------- Saved Results -------------------
elif page == "Saved Results":
    st.subheader("📂 Saved Results")

    csv_file = os.path.join(SAVE_DIR, "results.csv")
    if os.path.exists(csv_file):
        df = pd.read_csv(csv_file)

        for _, row in df.iterrows():
            st.markdown("---")
            cols = st.columns([1, 2])
            with cols[0]:
                if os.path.exists(row["Image"]):
                    st.image(row["Image"], caption="Saved Animal", use_container_width=True)
            with cols[1]:
                st.write(f"**Timestamp:** {row['Timestamp']}")
                st.write(f"**Body Length:** {row['Body Length (cm)']} cm")
                st.write(f"**Height at Withers:** {row['Height at Withers (cm)']} cm")
                st.write(f"**Chest Width:** {row['Chest Width (cm)']} cm")
                st.write(f"**Rump Angle:** {row['Rump Angle (°)']} °")
                st.write(f"**Aspect Ratio:** {row['Aspect Ratio']}")
                st.write(f"**ATC Score:** {row['ATC Score']}")

                pdf_file = os.path.join(SAVE_DIR, f"result_{row['Timestamp']}.pdf")
                if os.path.exists(pdf_file):
                    with open(pdf_file, "rb") as f:
                        st.download_button("⬇️ Download PDF", f, file_name=f"result_{row['Timestamp']}.pdf")
    else:
        st.info("No saved results found.")

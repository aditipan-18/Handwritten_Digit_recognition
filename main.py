
# import essential libraries-:
import streamlit as st
st.set_page_config(
    page_title="Digit Recognition System",
    page_icon="",
    layout="wide"
)
import tensorflow as tf
from PIL import Image
import numpy as np
import cv2
# Load model-:
model=tf.keras.models.load_model("ann_model.keras")
#specify the title-:
st.title("🔢Digit Recognition System ")
st.subheader("🧠 Artificial Neural Network")
st.divider()
# sidebar-:
st.sidebar.header(" 📒Project Details")
st.sidebar.write("**Model 🕸️:** Artificial Neural Network ")
st.sidebar.write("**Dataset 📚:** MNIST")
st.sidebar.write("**Frontend 🖥️:** Streamlit")
st.sidebar.write("**Framework 🏗️:** TensorFlow/Keras")
# upload file(image file which is used for recognition)-:
uploaded_file=st.file_uploader("Uploade the Images 📤",type=["jpg","jpeg","png"])
if uploaded_file is not None:
    #open Image
    image=Image.open(uploaded_file).convert('L')
    #L-Luminance---> Image will contain only shades of gray
    #convert image to array becoz model is trained on array not on image
    img=np.array(image)
    #resize to 28x28 
    img=cv2.resize(img,(28,28))
    #Invert image color
    img=255-img
    #normalisation
    img=img/255.0
    #reshape for prediction
    img=img.reshape(1,28,28)
    #prediction of digit
    prediction=model.predict(img)
    predicted_digit=np.argmax(prediction)
    st.divider()
    # side by side layout for image and result
    col1,col2=st.columns(2)
    with col1:
         with st.container(border=True):
              st.image(image,caption="Uploaded Image",width=150)
    with col2:
         with st.container(border=True):
              st.metric(label="Predicted Digit 🎯:", value=predicted_digit)
                   
    st.divider()
    col1,col2,col3=st.columns([1,2,1])
    with col2:
         st.write("💙Developed by Aditi Pandey | Deep Learning Project")


    

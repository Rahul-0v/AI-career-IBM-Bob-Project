import streamlit as st
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score

st.set_page_config(page_title="AI Career Recommendation", page_icon="🎓")
st.title("🎓 AI-Based Career Recommendation System")
st.write("Explore career paths that may match your skills.")
st.info("Educational demonstration only. This is not professional career advice.")

@st.cache_data
def load_data():
    return pd.read_csv("career_dataset.csv")

@st.cache_resource
def train_model(data):
    X=data.drop(columns=["Recommended_Career"])
    y=data["Recommended_Career"]
    X_train,X_test,y_train,y_test=train_test_split(
        X,y,test_size=0.20,random_state=42,stratify=y)
    model=DecisionTreeClassifier(max_depth=5,random_state=42)
    model.fit(X_train,y_train)
    return model,list(X.columns),accuracy_score(y_test,model.predict(X_test))

data=load_data()
model,features,accuracy=train_model(data)
st.subheader("Rate your skills from 0 to 100")
with st.form("skills"):
    vals=[
        st.slider("Programming",0,100,65),
        st.slider("Mathematics",0,100,60),
        st.slider("Communication",0,100,60),
        st.slider("Creativity",0,100,60),
        st.slider("Analytical Thinking",0,100,60),
        st.slider("Design",0,100,50),
        st.slider("Business",0,100,50)]
    submit=st.form_submit_button("Recommend My Career")
if submit:
    x=pd.DataFrame([vals],columns=features)
    pred=model.predict(x)[0]
    probs=model.predict_proba(x)[0]
    ranking=sorted(zip(model.classes_,probs),key=lambda p:p[1],reverse=True)
    st.success("Recommended career: "+pred)
    st.subheader("Estimated model match scores")
    st.bar_chart(pd.DataFrame({"Estimated match (%)":[p*100 for _,p in ranking]},
                              index=[name for name,_ in ranking]))
    st.caption("These are model estimates from a synthetic learning dataset, not employment probabilities.")
with st.expander("About the model"):
    st.write("A Decision Tree classifier is trained using seven skill ratings.")
    st.write(f"Held-out test accuracy: {accuracy:.2%}")
    st.write("The included dataset is synthetic and intended for demonstration.")

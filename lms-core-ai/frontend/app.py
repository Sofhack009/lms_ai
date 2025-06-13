"""
Streamlit UI for Shiksha Sutram LMS
"""
import streamlit as st
import requests
import pandas as pd
import plotly.express as px
from typing import Dict, Any
import json

# API Configuration
API_BASE_URL = "http://localhost:8000/api/v1"

def main():
    st.set_page_config(
        page_title="Shiksha Sutram LMS",
        page_icon="📚",
        layout="wide"
    )

    # Sidebar Navigation
    st.sidebar.title("Shiksha Sutram")
    page = st.sidebar.radio(
        "Navigation",
        ["Dashboard", "Student Profiles", "Content", "Analytics"]
    )

    if page == "Dashboard":
        show_dashboard()
    elif page == "Student Profiles":
        show_student_profiles()
    elif page == "Content":
        show_content()
    elif page == "Analytics":
        show_analytics()

def show_dashboard():
    """Display the main dashboard"""
    st.title("Dashboard")
    
    # Create three columns for metrics
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.metric(
            label="Total Students",
            value="1,234",
            delta="12%"
        )
    
    with col2:
        st.metric(
            label="Active Courses",
            value="45",
            delta="5%"
        )
    
    with col3:
        st.metric(
            label="Avg. Performance",
            value="78%",
            delta="3%"
        )
    
    # Add some charts
    st.subheader("Student Distribution")
    # Example data - replace with actual API call
    data = pd.DataFrame({
        'Category': ['Visual', 'Auditory', 'Reading', 'Kinesthetic'],
        'Count': [300, 400, 250, 284]
    })
    
    fig = px.pie(data, values='Count', names='Category', title='Learning Style Distribution')
    st.plotly_chart(fig)

def show_student_profiles():
    """Display student profiling interface"""
    st.title("Student Profiles")
    
    # Create tabs for different operations
    tab1, tab2, tab3 = st.tabs(["Profile Student", "Batch Profile", "View Profiles"])
    
    with tab1:
        st.subheader("Profile Single Student")
        
        # Form for student profiling
        with st.form("student_profile_form"):
            student_id = st.text_input("Student ID")
            text_data = st.text_area("Student Text Data (Optional)")
            
            # Feature inputs
            st.subheader("Student Features")
            col1, col2 = st.columns(2)
            
            with col1:
                engagement_score = st.slider("Engagement Score", 0.0, 1.0, 0.5)
                performance_score = st.slider("Performance Score", 0.0, 1.0, 0.5)
            
            with col2:
                participation_rate = st.slider("Participation Rate", 0.0, 1.0, 0.5)
                completion_rate = st.slider("Completion Rate", 0.0, 1.0, 0.5)
            
            include_feedback = st.checkbox("Include AI Feedback")
            
            submitted = st.form_submit_button("Generate Profile")
            
            if submitted:
                try:
                    # Prepare request data
                    features = {
                        "engagement_score": engagement_score,
                        "performance_score": performance_score,
                        "participation_rate": participation_rate,
                        "completion_rate": completion_rate
                    }
                    
                    data = {
                        "student_id": student_id,
                        "features": features,
                        "text_data": text_data if text_data else None,
                        "include_feedback": include_feedback
                    }
                    
                    # Make API call
                    response = requests.post(
                        f"{API_BASE_URL}/student/profile",
                        json=data
                    )
                    
                    if response.status_code == 200:
                        profile = response.json()
                        display_profile(profile)
                    else:
                        st.error(f"Error: {response.json()['detail']}")
                
                except Exception as e:
                    st.error(f"Error profiling student: {str(e)}")
    
    with tab2:
        st.subheader("Batch Profile Students")
        uploaded_file = st.file_uploader("Upload CSV file with student data", type=['csv'])
        
        if uploaded_file is not None:
            try:
                df = pd.read_csv(uploaded_file)
                st.write("Preview of uploaded data:")
                st.dataframe(df.head())
                
                if st.button("Process Batch"):
                    # Implement batch processing
                    st.info("Batch processing not implemented yet")
            
            except Exception as e:
                st.error(f"Error reading file: {str(e)}")
    
    with tab3:
        st.subheader("View Student Profiles")
        student_id = st.text_input("Enter Student ID to view profile")
        
        if st.button("Fetch Profile"):
            try:
                response = requests.get(f"{API_BASE_URL}/student/profile/{student_id}")
                
                if response.status_code == 200:
                    profile = response.json()
                    display_profile(profile)
                else:
                    st.error(f"Error: {response.json()['detail']}")
            
            except Exception as e:
                st.error(f"Error fetching profile: {str(e)}")

def show_content():
    """Display content recommendation interface"""
    st.title("Content Management")
    st.info("Content recommendation features coming soon!")

def show_analytics():
    """Display analytics dashboard"""
    st.title("Analytics Dashboard")
    st.info("Analytics features coming soon!")

def display_profile(profile: Dict[str, Any]):
    """Helper function to display student profile"""
    st.subheader("Profile Results")
    
    # Create columns for profile display
    col1, col2 = st.columns(2)
    
    with col1:
        st.metric("Profile Category", profile["profile_category"])
        st.metric("Confidence Score", f"{profile['confidence_score']:.2%}")
    
    with col2:
        st.subheader("Key Insights")
        for insight in profile["key_insights"]:
            st.write(f"• {insight}")
    
    st.subheader("Recommendations")
    for rec in profile["recommendations"]:
        st.write(f"• {rec}")
    
    if profile.get("feedback"):
        st.subheader("AI Feedback")
        st.write(profile["feedback"])

if __name__ == "__main__":
    main() 
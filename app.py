
import streamlit as st
import pandas as pd
import sqlite3
from datetime import datetime
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB

# =====================================
# PAGE CONFIGURATION
# =====================================

st.set_page_config(
    page_title="AI Campus Complaint Assistant",
    page_icon="🎓",
    layout="wide"
)

# =====================================
# PROFESSIONAL UI
# =====================================

st.markdown("""

/* Make all form labels visible */
.stTextInput label,
.stSelectbox label,
.stTextArea label,
.stRadio label,
.stWidgetLabel p {
    color: #14213D !important;
    font-weight: 700 !important;
    font-size: 16px !important;
}

/* Make typed text visible */
.stTextInput input,
.stTextArea textarea {
    background-color: #FFFFFF !important;
    color: #14213D !important;
    -webkit-text-fill-color: #14213D !important;
    border: 1px solid #9CB8C9 !important;
}

/* Make dropdown text visible */
.stSelectbox div,
[data-baseweb="select"] span {
    color: #14213D !important;
}

/* Make placeholder visible */
.stTextInput input::placeholder,
.stTextArea textarea::placeholder {
    color: #667085 !important;
    opacity: 1 !important;
}

<style>
.stApp {
    background-color: #F0F5FA;
}

[data-testid="stHeader"] {
    background-color: transparent;
}

.main-title {
    font-size: 38px;
    font-weight: 800;
    color: #14213D;
    text-align: center;
}

.subtitle {
    font-size: 17px;
    color: #008F83;
    text-align: center;
}

div.stButton > button {
    background-color: #008F83;
    color: white;
    border-radius: 10px;
    border: none;
    font-weight: bold;
    min-height: 42px;
}

div.stButton > button:hover {
    background-color: #006B63;
    color: white;
}

[data-testid="stMetric"] {
    background: white;
    padding: 18px;
    border-radius: 12px;
    border: 1px solid #DCE5EF;
}

.stTextInput input,
.stTextArea textarea {
    border-radius: 9px;
    background-color: white;
}

h1, h2, h3 {
    color: #14213D;
}

/* Input labels visible */
.stTextInput label,
.stSelectbox label,
.stTextArea label,
.stWidgetLabel p {
    color: #14213D !important;
    font-weight: bold !important;
}

/* Typed letters visible */
.stTextInput input,
.stTextArea textarea {
    background-color: #FFFFFF !important;
    color: #14213D !important;
    -webkit-text-fill-color: #14213D !important;
    border: 1px solid #9CB8C9 !important;
}

/* Department dropdown text visible */
[data-baseweb="select"] span {
    color: #14213D !important;
}

</style>
""", unsafe_allow_html=True)

# =====================================
# DATABASE CONNECTION
# =====================================

conn = sqlite3.connect(
    "complaints.db",
    check_same_thread=False
)

cursor = conn.cursor()

cursor.execute("""
CREATE TABLE IF NOT EXISTS complaints (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    student_name TEXT,
    department TEXT,
    complaint TEXT,
    category TEXT,
    priority TEXT
)
""")

conn.commit()

# Preserve existing records and add timestamp
columns = [
    row[1]
    for row in cursor.execute(
        "PRAGMA table_info(complaints)"
    ).fetchall()
]

if "created_at" not in columns:
    cursor.execute(
        "ALTER TABLE complaints ADD COLUMN created_at TEXT"
    )
    conn.commit()

cursor.execute("""
CREATE TABLE IF NOT EXISTS complaint_status (
    complaint_id INTEGER PRIMARY KEY,
    status TEXT DEFAULT 'Pending'
)
""")

conn.commit()

# =====================================
# MACHINE LEARNING DATASET
# =====================================

training_complaints = [
    "wifi not working",
    "internet connection is slow",
    "network problem",
    "internet not available",

    "computer lab system not working",
    "lab computer damaged",
    "software problem in laboratory",
    "computer is not starting",

    "classroom fan not working",
    "light is not working",
    "projector is damaged",
    "classroom maintenance problem",

    "drinking water not available",
    "washroom is not clean",
    "toilet problem",
    "water facility problem",

    "college bus is late",
    "bus transportation problem",
    "college bus not available"
]

training_categories = [
    "Network", "Network", "Network", "Network",
    "Laboratory", "Laboratory", "Laboratory", "Laboratory",
    "Maintenance", "Maintenance", "Maintenance", "Maintenance",
    "Facilities", "Facilities", "Facilities", "Facilities",
    "Transport", "Transport", "Transport"
]

# Train ML model

vectorizer = TfidfVectorizer()

X = vectorizer.fit_transform(training_complaints)

model = MultinomialNB()

model.fit(X, training_categories)

# =====================================
# AI PREDICTION FUNCTIONS
# =====================================

def predict_category(complaint):

    text = complaint.lower()

    prediction = model.predict(
        vectorizer.transform([complaint])
    )[0]

    if any(word in text for word in [
        "water", "washroom", "toilet", "drinking"
    ]):
        prediction = "Facilities"

    return prediction


def predict_priority(complaint):

    text = complaint.lower()

    if any(word in text for word in [
        "emergency",
        "entire college",
        "whole college",
        "server down"
    ]):
        return "High"

    elif any(word in text for word in [
        "not working",
        "broken",
        "damaged",
        "no internet",
        "no water",
        "water"
    ]):
        return "Medium"

    return "Low"


# =====================================
# HEADER
# =====================================

st.markdown(
    '<p class="main-title">🎓 AI Campus Complaint Assistant</p>',
    unsafe_allow_html=True
)

st.markdown(
    '<p class="subtitle">Smart AI-Powered College Complaint Management System</p>',
    unsafe_allow_html=True
)

st.divider()

# =====================================
# NAVIGATION
# =====================================

page = st.sidebar.radio(
    "Navigation",
    [
        "🏠 Home",
        "📝 Student Dashboard",
        "🔐 Admin Login"
    ]
)

st.sidebar.divider()

st.sidebar.info(
    "AI Campus Complaint Assistant\n\n"
    "Built using Python, Machine Learning and Streamlit."
)

# =====================================
# HOME PAGE
# =====================================

if page == "🏠 Home":

    st.title("Welcome to Smart Campus!")

    st.write(
        "An intelligent platform to submit, manage "
        "and track college complaints."
    )

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric("Technology", "AI + ML")

    with col2:
        st.metric("Database", "SQLite")

    with col3:
        st.metric("Platform", "Streamlit")

    st.divider()

    st.subheader("✨ Main Features")

    a, b, c = st.columns(3)

    with a:
        st.info(
            "**AI Prediction**\n\n"
            "Automatically predicts complaint categories."
        )

    with b:
        st.info(
            "**Smart Priority**\n\n"
            "Suggests High, Medium and Low priority."
        )

    with c:
        st.info(
            "**Admin Dashboard**\n\n"
            "Manage complaints and view analytics."
        )

    st.divider()

    st.subheader("🛠️ Technologies Used")

    st.write(
        "Python | Streamlit | Scikit-learn | "
        "Pandas | SQLite | Machine Learning"
    )

# =====================================
# STUDENT DASHBOARD
# =====================================

elif page == "📝 Student Dashboard":

    st.title("📝 Student Complaint Portal")

    st.write("Submit your college-related complaint below.")

    with st.form("complaint_form"):

        student_name = st.text_input(
            "Student Name",
            placeholder="Enter your name"
        )

        department = st.selectbox(
            "Department",
            [
                "CSE", "AIML", "ECE", "EEE",
                "MECH", "CIVIL", "Other"
            ]
        )

        complaint = st.text_area(
            "Describe Your Complaint",
            placeholder="Example: College Wi-Fi is not working..."
        )

        submitted = st.form_submit_button(
            "🚀 Submit Complaint",
            use_container_width=True
        )

    if submitted:

        if student_name.strip() and complaint.strip():

            category = predict_category(complaint)

            priority = predict_priority(complaint)

            created_at = datetime.now().strftime(
                "%Y-%m-%d %H:%M:%S"
            )

            cursor.execute("""
            INSERT INTO complaints
            (
                student_name,
                department,
                complaint,
                category,
                priority,
                created_at
            )
            VALUES (?, ?, ?, ?, ?, ?)
            """, (
                student_name.strip(),
                department,
                complaint.strip(),
                category,
                priority,
                created_at
            ))

            conn.commit()

            st.success(
                "Complaint submitted successfully!"
            )

            st.subheader("🤖 AI Prediction Result")

            col1, col2 = st.columns(2)

            with col1:
                st.metric(
                    "Predicted Category",
                    category
                )

            with col2:
                st.metric(
                    "Suggested Priority",
                    priority
                )

            st.info(
                "Your complaint has been saved successfully."
            )

        else:
            st.warning(
                "Please enter your name and complaint."
            )

# =====================================
# ADMIN LOGIN
# =====================================

elif page == "🔐 Admin Login":

    st.title("🔐 Admin Login")

    ADMIN_PASSWORD = st.secrets["ADMIN_PASSWORD"]

    if "admin_logged_in" not in st.session_state:
        st.session_state.admin_logged_in = False

    if not st.session_state.admin_logged_in:

        password = st.text_input(
            "Enter Admin Password",
            type="password"
        )

        if st.button("Login"):

            if password == ADMIN_PASSWORD:

                st.session_state.admin_logged_in = True

                st.success("Login successful!")

                st.rerun()

            else:
                st.error("Incorrect password!")

    else:

        st.success("Welcome Admin!")

        if st.button("Logout"):

            st.session_state.admin_logged_in = False

            st.rerun()

        st.divider()

        st.title("🛠️ Admin Dashboard")

        # =====================================
        # ADMIN DATA
        # =====================================

        admin_data = pd.read_sql_query("""
        SELECT
            c.id,
            c.student_name,
            c.department,
            c.complaint,
            c.category,
            c.priority,
            c.created_at,
            COALESCE(s.status, 'Pending') AS status
        FROM complaints c
        LEFT JOIN complaint_status s
        ON c.id = s.complaint_id
        ORDER BY c.id DESC
        """, conn)

        total = len(admin_data)

        pending = (
            (admin_data["status"] == "Pending").sum()
            if not admin_data.empty else 0
        )

        progress = (
            (admin_data["status"] == "In Progress").sum()
            if not admin_data.empty else 0
        )

        resolved = (
            (admin_data["status"] == "Resolved").sum()
            if not admin_data.empty else 0
        )

        # =====================================
        # DASHBOARD METRICS
        # =====================================

        col1, col2, col3, col4 = st.columns(4)

        col1.metric("Total Complaints", total)
        col2.metric("Pending", pending)
        col3.metric("In Progress", progress)
        col4.metric("Resolved", resolved)

        st.divider()

        # =====================================
        # SEARCH AND FILTER
        # =====================================

        st.subheader("📋 All Student Complaints")

        if not admin_data.empty:

            search = st.text_input(
                "🔍 Search by student name or complaint"
            )

            filter_status = st.selectbox(
                "Filter by Status",
                [
                    "All",
                    "Pending",
                    "In Progress",
                    "Resolved"
                ]
            )

            filter_priority = st.selectbox(
                "Filter by Priority",
                [
                    "All",
                    "High",
                    "Medium",
                    "Low"
                ]
            )

            filtered_data = admin_data.copy()

            if search.strip():

                filtered_data = filtered_data[
                    filtered_data["student_name"].str.contains(
                        search,
                        case=False,
                        na=False
                    )
                    |
                    filtered_data["complaint"].str.contains(
                        search,
                        case=False,
                        na=False
                    )
                ]

            if filter_status != "All":

                filtered_data = filtered_data[
                    filtered_data["status"] == filter_status
                ]

            if filter_priority != "All":

                filtered_data = filtered_data[
                    filtered_data["priority"] == filter_priority
                ]

            st.dataframe(
                filtered_data,
                use_container_width=True,
                hide_index=True
            )

            # =====================================
            # STATUS UPDATE
            # =====================================

            st.divider()

            st.subheader("✏️ Update Complaint Status")

            selected_id = st.selectbox(
                "Select Complaint ID",
                admin_data["id"].tolist()
            )

            new_status = st.selectbox(
                "Select New Status",
                [
                    "Pending",
                    "In Progress",
                    "Resolved"
                ]
            )

            if st.button("Update Status"):

                cursor.execute("""
                INSERT INTO complaint_status
                (complaint_id, status)
                VALUES (?, ?)
                ON CONFLICT(complaint_id)
                DO UPDATE SET status = excluded.status
                """, (selected_id, new_status))

                conn.commit()

                st.success(
                    "Complaint status updated successfully!"
                )

                st.rerun()

            # =====================================
            # CSV DOWNLOAD
            # =====================================

            st.divider()

            st.subheader("📥 Download Reports")

            csv_data = admin_data.to_csv(
                index=False
            ).encode("utf-8-sig")

            st.download_button(
                "Download Complaints CSV",
                data=csv_data,
                file_name="campus_complaints.csv",
                mime="text/csv"
            )

            # =====================================
            # ANALYTICS
            # =====================================

            st.divider()

            st.title("📊 Complaint Analytics")

            col1, col2 = st.columns(2)

            with col1:

                st.subheader("Priority Analysis")

                st.bar_chart(
                    admin_data["priority"].value_counts()
                )

            with col2:

                st.subheader("Status Analysis")

                st.bar_chart(
                    admin_data["status"].value_counts()
                )

            st.subheader("Category Analysis")

            st.bar_chart(
                admin_data["category"].value_counts()
            )

        else:

            st.info("No complaints available yet.")


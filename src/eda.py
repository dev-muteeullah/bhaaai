import pandas as pd

student_info = pd.read_csv("data/studentInfo.csv")
student_assessment = pd.read_csv("data/studentAssessment.csv")
student_vle = pd.read_csv("data/studentVle.csv")
vle = pd.read_csv("data/vle.csv")
assessments = pd.read_csv("data/assessments.csv")
courses = pd.read_csv("data/courses.csv")
student_registration = pd.read_csv("data/studentRegistration.csv")

datasets = {
    "Student Info": student_info,
    "Student Assessment": student_assessment,
    "Student VLE": student_vle,
    "VLE": vle,
    "Assessments": assessments,
    "Courses": courses,
    "Registration": student_registration
}

for name, df in datasets.items():
    print("=" * 50)
    print(name)
    print(df.isnull().sum())

    print("\n" + "=" * 50)
print("Data Types - Student Info")
print(student_info.dtypes)

print("\n" + "=" * 50)
print("Data Types - Student Assessment")
print(student_assessment.dtypes)

print("\n" + "=" * 50)
print("Data Types - Student VLE")
print(student_vle.dtypes)

print(student_info.describe())
print(student_assessment.describe())
print(student_vle.describe())

print(student_info["final_result"].value_counts())

print("\nFinal Result Distribution")
print(student_info["final_result"].value_counts())



import matplotlib.pyplot as plt

student_info["final_result"].value_counts().plot(kind="bar")

plt.title("Distribution of Final Result")
plt.xlabel("Final Result")
plt.ylabel("Number of Students")
plt.tight_layout()
plt.show()

# Gender Distribution
student_info["gender"].value_counts().plot(
    kind="bar",
    title="Gender Distribution"
)

plt.xlabel("Gender")
plt.ylabel("Count")
plt.tight_layout()
plt.show()

#Age Distribution
student_info["age_band"].value_counts().plot(
    kind="bar",
    title="Age Band Distribution"
)

plt.xlabel("Age Band")
plt.ylabel("Count")
plt.tight_layout()
plt.show()

#Highest Education
student_info["highest_education"].value_counts().plot(
    kind="bar",
    title="Highest Education"
)

plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

#Studied Credits Distribution
student_info["studied_credits"].hist(bins=20)

plt.title("Studied Credits")
plt.xlabel("Credits")
plt.ylabel("Frequency")
plt.show()

#Previous Attempts
student_info["num_of_prev_attempts"].hist(bins=10)

plt.title("Previous Attempts")
plt.xlabel("Attempts")
plt.ylabel("Students")
plt.show()

#Assessment Scores
student_assessment["score"].hist(bins=20)

plt.title("Assessment Scores")
plt.xlabel("Score")
plt.ylabel("Frequency")
plt.show()

#LMS Clicks
clicks = student_vle.groupby("id_student")["sum_click"].sum()

clicks.hist(bins=30)

plt.title("Total LMS Clicks")
plt.xlabel("Clicks")
plt.ylabel("Students")
plt.show()
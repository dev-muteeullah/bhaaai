import pandas as pd

# Load all datasets
student_info = pd.read_csv("data/studentInfo.csv")
student_assessment = pd.read_csv("data/studentAssessment.csv")
student_vle = pd.read_csv("data/studentVle.csv")
vle = pd.read_csv("data/vle.csv")
assessments = pd.read_csv("data/assessments.csv")
courses = pd.read_csv("data/courses.csv")
student_registration = pd.read_csv("data/studentRegistration.csv")

print("All datasets loaded successfully!\n")

print("Student Info:", student_info.shape)
print("Student Assessment:", student_assessment.shape)
print("Student VLE:", student_vle.shape)
print("VLE:", vle.shape)
print("Assessments:", assessments.shape)
print("Courses:", courses.shape)
print("Student Registration:", student_registration.shape)

print("\n============================")
print("Student Info Columns")
print(student_info.columns)

print("\n============================")
print("Student Assessment Columns")
print(student_assessment.columns)

print("\n============================")
print("Student VLE Columns")
print(student_vle.columns)

print("\n============================")
print("VLE Columns")
print(vle.columns)

print("\n============================")
print("Assessments Columns")
print(assessments.columns)

print("\n============================")
print("Courses Columns")
print(courses.columns)

print("\n============================")
print("Student Registration Columns")
print(student_registration.columns)

print("\nStudent Info")
print(student_info.head())

print("\nStudent Assessment")
print(student_assessment.head())

print("\nStudent VLE")
print(student_vle.head())

print("\nVLE")
print(vle.head())

print("\nAssessments")
print(assessments.head())

print("\nRegistration")
print(student_registration.head())
import tkinter as tk
from pathlib import Path
from tkinter import messagebox
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score
)


# ============================================================
# 1. LOAD DATASET
# ============================================================

try:
    project_dir = Path(__file__).resolve().parent
    data_path = project_dir / "diabetes.csv"
    data = pd.read_csv(data_path)

except FileNotFoundError:
    print("ERROR: diabetes.csv not found!")
    print(f"Tried to load: {project_dir / 'diabetes.csv'}")
    print("Make sure diabetes.csv is inside the project folder.")
    exit()


# ============================================================
# 2. CLEAN DATA
# ============================================================

# Fill missing numeric values with median
data = data.fillna(data.median(numeric_only=True))


# Target column
target_column = "Outcome"


# Features and target
X = data.drop(target_column, axis=1)
y = data[target_column]


# ============================================================
# 3. SPLIT DATA
# ============================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)


# ============================================================
# 4. FEATURE SCALING
# ============================================================

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)

X_test_scaled = scaler.transform(X_test)


# ============================================================
# 5. TRAIN LOGISTIC REGRESSION MODEL
# ============================================================

model = LogisticRegression(
    max_iter=1000
)

model.fit(
    X_train_scaled,
    y_train
)


# ============================================================
# 6. MODEL EVALUATION
# ============================================================

y_pred = model.predict(
    X_test_scaled
)


# Accuracy
accuracy = accuracy_score(
    y_test,
    y_pred
)


# Precision
precision = precision_score(
    y_test,
    y_pred,
    zero_division=0
)


# Recall
recall = recall_score(
    y_test,
    y_pred,
    zero_division=0
)


# F1 Score
f1 = f1_score(
    y_test,
    y_pred,
    zero_division=0
)


# Confusion Matrix
conf_matrix = confusion_matrix(
    y_test,
    y_pred
)


# ============================================================
# 7. SAMPLE DATA
# ============================================================

sample_fields = {
    "Pregnancies": "Pregnancies",
    "Glucose": "Glucose",
    "Blood Pressure": "BloodPressure",
    "Skin Thickness": "SkinThickness",
    "Insulin": "Insulin",
    "BMI": "BMI",
    "Diabetes Pedigree Function": "DiabetesPedigreeFunction",
    "Age": "Age"
}


# ============================================================
# 8. PREDICTION FUNCTION
# ============================================================

def predict_diabetes():

    try:

        # ----------------------------------------------------
        # Read values
        # ----------------------------------------------------

        pregnancies = float(
            entries["Pregnancies"].get()
        )

        glucose = float(
            entries["Glucose"].get()
        )

        blood_pressure = float(
            entries["Blood Pressure"].get()
        )

        skin_thickness = float(
            entries["Skin Thickness"].get()
        )

        insulin = float(
            entries["Insulin"].get()
        )

        bmi = float(
            entries["BMI"].get()
        )

        diabetes_pedigree = float(
            entries["Diabetes Pedigree Function"].get()
        )

        age = float(
            entries["Age"].get()
        )


        # ----------------------------------------------------
        # Validation
        # ----------------------------------------------------

        if pregnancies < 0:
            messagebox.showerror(
                "Invalid Input",
                "Pregnancies cannot be negative."
            )
            return


        if glucose <= 0:
            messagebox.showerror(
                "Invalid Input",
                "Glucose must be greater than 0."
            )
            return


        if blood_pressure < 0:
            messagebox.showerror(
                "Invalid Input",
                "Blood Pressure cannot be negative."
            )
            return


        if skin_thickness < 0:
            messagebox.showerror(
                "Invalid Input",
                "Skin Thickness cannot be negative."
            )
            return


        if insulin < 0:
            messagebox.showerror(
                "Invalid Input",
                "Insulin cannot be negative."
            )
            return


        if bmi <= 0:
            messagebox.showerror(
                "Invalid Input",
                "BMI must be greater than 0."
            )
            return


        if diabetes_pedigree < 0:
            messagebox.showerror(
                "Invalid Input",
                "Diabetes Pedigree Function cannot be negative."
            )
            return


        if age <= 0:
            messagebox.showerror(
                "Invalid Input",
                "Age must be greater than 0."
            )
            return


        # ----------------------------------------------------
        # Create patient DataFrame
        # ----------------------------------------------------

        patient = pd.DataFrame([
            {
                "Pregnancies": pregnancies,
                "Glucose": glucose,
                "BloodPressure": blood_pressure,
                "SkinThickness": skin_thickness,
                "Insulin": insulin,
                "BMI": bmi,
                "DiabetesPedigreeFunction": diabetes_pedigree,
                "Age": age
            }
        ])


        # ----------------------------------------------------
        # Scale patient data
        # ----------------------------------------------------

        patient_scaled = scaler.transform(
            patient
        )


        # ----------------------------------------------------
        # Prediction
        # ----------------------------------------------------

        prediction = model.predict(
            patient_scaled
        )


        probabilities = model.predict_proba(
            patient_scaled
        )


        # Probability values
        no_diabetes_probability = (
            probabilities[0][0] * 100
        )

        diabetes_probability = (
            probabilities[0][1] * 100
        )


        # ----------------------------------------------------
        # Display prediction
        # ----------------------------------------------------

        if prediction[0] == 1:

            result_label.config(
                text="⚠  DIABETES PREDICTED",
                fg="#ff4d6d"
            )

        else:

            result_label.config(
                text="✓  NO DIABETES PREDICTED",
                fg="#00e676"
            )


        # ----------------------------------------------------
        # Display probabilities
        # ----------------------------------------------------

        probability_label.config(
            text=(
                f"Diabetes Probability: "
                f"{diabetes_probability:.2f}%\n"
                f"No Diabetes Probability: "
                f"{no_diabetes_probability:.2f}%"
            )
        )


        # ----------------------------------------------------
        # Update status
        # ----------------------------------------------------

        status_label.config(
            text="Prediction completed successfully",
            fg="#00e5ff"
        )


    except ValueError:

        messagebox.showerror(
            "Invalid Input",
            "Please enter valid numerical values in all fields."
        )


# ============================================================
# 9. LOAD SAMPLE DATA
# ============================================================

def load_sample_data():

    random_row = data.sample(n=1).iloc[0]

    for field, column_name in sample_fields.items():

        value = random_row[column_name]

        entries[field].delete(
            0,
            tk.END
        )

        entries[field].insert(
            0,
            str(value)
        )


    result_label.config(
        text="Sample data loaded",
        fg="#00e5ff"
    )


    probability_label.config(
        text="Click PREDICT DIABETES to analyze"
    )


    status_label.config(
        text="Demo patient data loaded",
        fg="#00e5ff"
    )


# ============================================================
# 10. CLEAR ALL FIELDS
# ============================================================

def clear_fields():

    for entry in entries.values():

        entry.delete(
            0,
            tk.END
        )


    result_label.config(
        text="Prediction will appear here",
        fg="#aaaaaa"
    )


    probability_label.config(
        text=""
    )


    status_label.config(
        text="Ready for prediction",
        fg="#777777"
    )


# ============================================================
# 11. MODEL INFORMATION
# ============================================================

def show_model_info():

    messagebox.showinfo(
        "Model Information",

        f"DIABETES PREDICTION MODEL\n"
        f"────────────────────────────\n\n"

        f"Algorithm:\n"
        f"Logistic Regression\n\n"

        f"Dataset Records:\n"
        f"{len(data)}\n\n"

        f"Training Samples:\n"
        f"{len(X_train)}\n\n"

        f"Testing Samples:\n"
        f"{len(X_test)}\n\n"

        f"Model Accuracy:\n"
        f"{accuracy * 100:.2f}%\n\n"

        f"Features Used:\n"
        f"{len(X.columns)}\n\n"

        f"Target:\n"
        f"Outcome"
    )


# ============================================================
# 12. SIMPLE CONFUSION MATRIX
# ============================================================

def show_confusion_matrix():

    tn, fp, fn, tp = conf_matrix.ravel()


    messagebox.showinfo(
        "Confusion Matrix",

        f"CONFUSION MATRIX\n"
        f"────────────────────\n\n"

        f"True Negative  : {tn}\n"
        f"False Positive : {fp}\n"
        f"False Negative : {fn}\n"
        f"True Positive  : {tp}\n\n"

        f"Matrix:\n"
        f"[[{tn}  {fp}]\n"
        f" [{fn}  {tp}]]"
    )


# ============================================================
# 13. MODEL PERFORMANCE WINDOW
# ============================================================

def show_model_performance():

    # Create new window
    performance_window = tk.Toplevel(root)

    performance_window.title(
        "Model Performance"
    )

    performance_window.geometry(
        "720x650"
    )

    performance_window.configure(
        bg="#0d151c"
    )

    performance_window.resizable(
        False,
        False
    )


    # --------------------------------------------------------
    # TITLE
    # --------------------------------------------------------

    title = tk.Label(
        performance_window,
        text="📊  MODEL PERFORMANCE",
        font=("Segoe UI", 22, "bold"),
        fg="#00e5ff",
        bg="#0d151c"
    )

    title.pack(
        pady=(25, 5)
    )


    subtitle = tk.Label(
        performance_window,
        text="Logistic Regression Evaluation",
        font=("Segoe UI", 11),
        fg="#8fa3b3",
        bg="#0d151c"
    )

    subtitle.pack(
        pady=(0, 20)
    )


    # --------------------------------------------------------
    # METRICS FRAME
    # --------------------------------------------------------

    metrics_frame = tk.Frame(
        performance_window,
        bg="#17232d"
    )

    metrics_frame.pack(
        padx=35,
        fill="x"
    )


    metrics = [
        ("Accuracy", accuracy),
        ("Precision", precision),
        ("Recall", recall),
        ("F1 Score", f1)
    ]


    for i, (name, value) in enumerate(metrics):

        metric_box = tk.Frame(
            metrics_frame,
            bg="#17232d"
        )

        metric_box.grid(
            row=0,
            column=i,
            padx=12,
            pady=20
        )


        value_label = tk.Label(
            metric_box,
            text=f"{value * 100:.2f}%",
            font=("Segoe UI", 18, "bold"),
            fg="#00e5ff",
            bg="#17232d"
        )

        value_label.pack()


        name_label = tk.Label(
            metric_box,
            text=name,
            font=("Segoe UI", 9),
            fg="#b8c6d0",
            bg="#17232d"
        )

        name_label.pack(
            pady=(3, 0)
        )


    # --------------------------------------------------------
    # CONFUSION MATRIX TITLE
    # --------------------------------------------------------

    matrix_title = tk.Label(
        performance_window,
        text="CONFUSION MATRIX",
        font=("Segoe UI", 13, "bold"),
        fg="#00e5ff",
        bg="#0d151c"
    )

    matrix_title.pack(
        pady=(25, 10)
    )


    # --------------------------------------------------------
    # GET MATRIX VALUES
    # --------------------------------------------------------

    tn = conf_matrix[0][0]
    fp = conf_matrix[0][1]
    fn = conf_matrix[1][0]
    tp = conf_matrix[1][1]


    # --------------------------------------------------------
    # MATRIX FRAME
    # --------------------------------------------------------

    matrix_frame = tk.Frame(
        performance_window,
        bg="#17232d"
    )

    matrix_frame.pack(
        padx=40
    )


    # --------------------------------------------------------
    # COLUMN HEADERS
    # --------------------------------------------------------

    tk.Label(
        matrix_frame,
        text="",
        bg="#17232d",
        width=18
    ).grid(
        row=0,
        column=0
    )


    tk.Label(
        matrix_frame,
        text="Predicted\nNo Diabetes",
        font=("Segoe UI", 9, "bold"),
        fg="#b8c6d0",
        bg="#17232d",
        width=16
    ).grid(
        row=0,
        column=1,
        padx=4,
        pady=8
    )


    tk.Label(
        matrix_frame,
        text="Predicted\nDiabetes",
        font=("Segoe UI", 9, "bold"),
        fg="#b8c6d0",
        bg="#17232d",
        width=16
    ).grid(
        row=0,
        column=2,
        padx=4,
        pady=8
    )


    # --------------------------------------------------------
    # ROW 1
    # --------------------------------------------------------

    tk.Label(
        matrix_frame,
        text="Actual\nNo Diabetes",
        font=("Segoe UI", 9, "bold"),
        fg="#b8c6d0",
        bg="#17232d",
        width=18
    ).grid(
        row=1,
        column=0,
        padx=4,
        pady=4
    )


    tk.Label(
        matrix_frame,
        text=str(tn),
        font=("Segoe UI", 20, "bold"),
        fg="white",
        bg="#243542",
        width=12,
        height=2
    ).grid(
        row=1,
        column=1,
        padx=4,
        pady=4
    )


    tk.Label(
        matrix_frame,
        text=str(fp),
        font=("Segoe UI", 20, "bold"),
        fg="white",
        bg="#243542",
        width=12,
        height=2
    ).grid(
        row=1,
        column=2,
        padx=4,
        pady=4
    )


    # --------------------------------------------------------
    # ROW 2
    # --------------------------------------------------------

    tk.Label(
        matrix_frame,
        text="Actual\nDiabetes",
        font=("Segoe UI", 9, "bold"),
        fg="#b8c6d0",
        bg="#17232d",
        width=18
    ).grid(
        row=2,
        column=0,
        padx=4,
        pady=4
    )


    tk.Label(
        matrix_frame,
        text=str(fn),
        font=("Segoe UI", 20, "bold"),
        fg="white",
        bg="#243542",
        width=12,
        height=2
    ).grid(
        row=2,
        column=1,
        padx=4,
        pady=4
    )


    tk.Label(
        matrix_frame,
        text=str(tp),
        font=("Segoe UI", 20, "bold"),
        fg="white",
        bg="#243542",
        width=12,
        height=2
    ).grid(
        row=2,
        column=2,
        padx=4,
        pady=4
    )


    # --------------------------------------------------------
    # MATRIX EXPLANATION
    # --------------------------------------------------------

    explanation = tk.Label(
        performance_window,
        text=(
            f"True Negative: {tn}    |    "
            f"False Positive: {fp}\n"
            f"False Negative: {fn}    |    "
            f"True Positive: {tp}"
        ),
        font=("Segoe UI", 9),
        fg="#9eabb4",
        bg="#0d151c"
    )

    explanation.pack(
        pady=15
    )


    # --------------------------------------------------------
    # CLOSE BUTTON
    # --------------------------------------------------------

    close_button = tk.Button(
        performance_window,
        text="CLOSE",
        command=performance_window.destroy,
        font=("Segoe UI", 10, "bold"),
        bg="#394b59",
        fg="white",
        activebackground="#4d6270",
        activeforeground="white",
        relief="flat",
        cursor="hand2",
        padx=35,
        pady=8
    )

    close_button.pack(
        pady=5
    )


# ============================================================
# 14. MAIN WINDOW
# ============================================================

root = tk.Tk()

root.title(
    "Diabetes Prediction System"
)


# Use a screen-friendly height so the full window fits on normal displays
root.geometry(
    "900x920"
)


root.configure(
    bg="#0d171c"
)


root.resizable(
    True,
    True
)


# ============================================================
# SCROLLABLE MAIN AREA
# ============================================================

canvas = tk.Canvas(
    root,
    bg="#0d171c",
    highlightthickness=0
)

scrollbar = tk.Scrollbar(
    root,
    orient="vertical",
    command=canvas.yview
)

canvas.configure(
    yscrollcommand=scrollbar.set
)

scrollbar.pack(
    side="right",
    fill="y"
)

canvas.pack(
    side="left",
    fill="both",
    expand=True,
    padx=(10, 0),
    pady=10
)

content_frame = tk.Frame(
    canvas,
    bg="#0d171c"
)

canvas.create_window(
    (0, 0),
    window=content_frame,
    anchor="nw"
)


def _on_canvas_configure(event):
    canvas.configure(
        scrollregion=canvas.bbox("all")
    )


content_frame.bind(
    "<Configure>",
    _on_canvas_configure
)


# Optional mouse wheel scrolling for convenience

def _on_mousewheel(event):
    canvas.yview_scroll(
        int(-1 * (event.delta / 120)),
        "units"
    )


canvas.bind_all(
    "<MouseWheel>",
    _on_mousewheel
)


# ============================================================
# HEADER
# ============================================================

header = tk.Frame(
    content_frame,
    bg="#0d151c"
)

header.pack(
    fill="x",
    pady=(20, 5)
)


title_label = tk.Label(
    header,
    text="🩺  DIABETES PREDICTION SYSTEM",
    font=("Segoe UI", 24, "bold"),
    fg="#00e5ff",
    bg="#0d151c"
)

title_label.pack()


subtitle_label = tk.Label(
    header,
    text="Machine Learning  •  Logistic Regression",
    font=("Segoe UI", 11),
    fg="#8fa3b3",
    bg="#0d151c"
)

subtitle_label.pack(
    pady=(5, 0)
)


# ============================================================
# MAIN CARD
# ============================================================

main_frame = tk.Frame(
    content_frame,
    bg="#17232d"
)

main_frame.pack(
    padx=35,
    pady=15,
    fill="x"
)


# ============================================================
# PATIENT INFORMATION TITLE
# ============================================================

input_title = tk.Label(
    main_frame,
    text="PATIENT INFORMATION",
    font=("Segoe UI", 13, "bold"),
    fg="#00e5ff",
    bg="#17232d"
)

input_title.grid(
    row=0,
    column=0,
    columnspan=2,
    pady=(16, 10)
)


# ============================================================
# INPUT FIELDS
# ============================================================

fields = [
    "Pregnancies",
    "Glucose",
    "Blood Pressure",
    "Skin Thickness",
    "Insulin",
    "BMI",
    "Diabetes Pedigree Function",
    "Age"
]


entries = {}


for i, field in enumerate(fields):

    row = i + 1


    # Label
    label = tk.Label(
        main_frame,
        text=field,
        font=("Segoe UI", 10),
        fg="#d7e0e7",
        bg="#17232d",
        anchor="w"
    )

    label.grid(
        row=row,
        column=0,
        padx=(35, 20),
        pady=5,
        sticky="w"
    )


    # Entry
    entry = tk.Entry(
        main_frame,
        font=("Segoe UI", 10),
        bg="#243542",
        fg="white",
        insertbackground="white",
        relief="flat",
        width=32
    )

    entry.grid(
        row=row,
        column=1,
        padx=(10, 35),
        pady=5,
        ipady=5
    )


    entries[field] = entry


# ============================================================
# BUTTON FRAME
# ============================================================

button_frame = tk.Frame(
    main_frame,
    bg="#17232d"
)

button_frame.grid(
    row=9,
    column=0,
    columnspan=2,
    pady=(14, 18)
)


# ============================================================
# PREDICT BUTTON
# ============================================================

predict_button = tk.Button(
    button_frame,
    text="🔍  PREDICT DIABETES",
    command=predict_diabetes,
    font=("Segoe UI", 10, "bold"),
    bg="#00bcd4",
    fg="white",
    activebackground="#0097a7",
    activeforeground="white",
    relief="flat",
    cursor="hand2",
    padx=18,
    pady=9
)

predict_button.grid(
    row=0,
    column=0,
    padx=4
)


# ============================================================
# LOAD SAMPLE BUTTON
# ============================================================

sample_button = tk.Button(
    button_frame,
    text="⚡  LOAD SAMPLE",
    command=load_sample_data,
    font=("Segoe UI", 10, "bold"),
    bg="#394b59",
    fg="white",
    activebackground="#4d6270",
    activeforeground="white",
    relief="flat",
    cursor="hand2",
    padx=18,
    pady=9
)

sample_button.grid(
    row=0,
    column=1,
    padx=4
)


# ============================================================
# CLEAR BUTTON
# ============================================================

clear_button = tk.Button(
    button_frame,
    text="↻  CLEAR",
    command=clear_fields,
    font=("Segoe UI", 10, "bold"),
    bg="#394b59",
    fg="white",
    activebackground="#4d6270",
    activeforeground="white",
    relief="flat",
    cursor="hand2",
    padx=20,
    pady=9
)

clear_button.grid(
    row=0,
    column=2,
    padx=4
)


# ============================================================
# MODEL INFO BUTTON
# ============================================================

info_button = tk.Button(
    button_frame,
    text="ℹ  MODEL INFO",
    command=show_model_info,
    font=("Segoe UI", 10, "bold"),
    bg="#394b59",
    fg="white",
    activebackground="#4d6270",
    activeforeground="white",
    relief="flat",
    cursor="hand2",
    padx=18,
    pady=9
)

info_button.grid(
    row=0,
    column=3,
    padx=4
)


# ============================================================
# MATRIX BUTTON
# ============================================================

matrix_button = tk.Button(
    button_frame,
    text="📊  MATRIX",
    command=show_confusion_matrix,
    font=("Segoe UI", 10, "bold"),
    bg="#394b59",
    fg="white",
    activebackground="#4d6270",
    activeforeground="white",
    relief="flat",
    cursor="hand2",
    padx=18,
    pady=9
)

matrix_button.grid(
    row=0,
    column=4,
    padx=4
)


# ============================================================
# PERFORMANCE BUTTON
# ============================================================

performance_button = tk.Button(
    button_frame,
    text="📈  PERFORMANCE",
    command=show_model_performance,
    font=("Segoe UI", 10, "bold"),
    bg="#394b59",
    fg="white",
    activebackground="#4d6270",
    activeforeground="white",
    relief="flat",
    cursor="hand2",
    padx=18,
    pady=9
)

performance_button.grid(
    row=1,
    column=0,
    columnspan=5,
    pady=(10, 0)
)


# ============================================================
# RESULT CARD
# ============================================================

result_frame = tk.Frame(
    content_frame,
    bg="#111b23",
    height=145
)

result_frame.pack(
    fill="x",
    padx=35,
    pady=(0, 10)
)

result_frame.pack_propagate(
    False
)


result_title = tk.Label(
    result_frame,
    text="PREDICTION RESULT",
    font=("Segoe UI", 11, "bold"),
    fg="#00e5ff",
    bg="#111b23"
)

result_title.pack(
    pady=(12, 3)
)


result_label = tk.Label(
    result_frame,
    text="Prediction will appear here",
    font=("Segoe UI", 17, "bold"),
    fg="#aaaaaa",
    bg="#111b23"
)

result_label.pack()


probability_label = tk.Label(
    result_frame,
    text="",
    font=("Segoe UI", 10),
    fg="#d5dce1",
    bg="#111b23"
)

probability_label.pack(
    pady=(4, 2)
)


status_label = tk.Label(
    result_frame,
    text="Ready for prediction",
    font=("Segoe UI", 9),
    fg="#777777",
    bg="#111b23"
)

status_label.pack()


# ============================================================
# ACCURACY CARD
# ============================================================

accuracy_frame = tk.Frame(
    content_frame,
    bg="#17232d"
)

accuracy_frame.pack(
    fill="x",
    padx=35,
    pady=(0, 8)
)


accuracy_label = tk.Label(
    accuracy_frame,
    text=(
        f"MODEL ACCURACY   {accuracy * 100:.2f}%"
        f"     |     DATASET   {len(data)} RECORDS"
        f"     |     TEST SAMPLES   {len(X_test)}"
    ),
    font=("Segoe UI", 9, "bold"),
    fg="#00e5ff",
    bg="#17232d"
)

accuracy_label.pack(
    pady=9
)


# ============================================================
# FOOTER
# ============================================================

footer = tk.Label(
    content_frame,
    text="InternPe AI/ML Week 1 Project  •  Diabetes Prediction Model",
    font=("Segoe UI", 9),
    fg="#667783",
    bg="#0d151c"
)

footer.pack(
    pady=(0, 5)
)


# ============================================================
# AUTO-FILL SAMPLE DATA
# ============================================================

load_sample_data()


# ============================================================
# START APPLICATION
# ============================================================

root.mainloop()
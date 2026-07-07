import tkinter as tk
from tkinter import filedialog, messagebox
import pandas as pd
import numpy as np
from PIL import Image, ImageTk

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report


# =====================================================
#                COLOR THEME
# =====================================================

BG_COLOR = "#F4F8FB"
HEADER_COLOR = "#0B3C5D"
BUTTON_COLOR = "#2563EB"
BUTTON_TEXT = "white"
TITLE_COLOR = "#0B3C5D"
LABEL_COLOR = "#1E3A5F"
ENTRY_BG = "white"
ENTRY_BORDER = "#D1D5DB"
SUCCESS_COLOR = "#16A34A"
BACK_COLOR = "#6B7280"

FONT_TITLE = ("Times New Roman", 22, "bold")
FONT_SUBTITLE = ("Helvetica", 16, "bold")
FONT_LABEL = ("Calibri", 13, "bold")
FONT_BUTTON = ("Helvetica", 13, "bold")
FONT_ENTRY = ("Calibri", 12)


# =====================================================
#             GLOBAL VARIABLES
# =====================================================

df = None
X = None
y = None

classifier = None
scaler = None

indep_selected = None


# =====================================================
#             COMMON BUTTON STYLE
# =====================================================

BUTTON_WIDTH = 20
BUTTON_HEIGHT = 2


# =====================================================
#            LOAD DATASET FUNCTION
# =====================================================

def load_dataset():

    global df

    file_path = filedialog.askopenfilename(
        filetypes=[(r"C:\Users\ksthi\Downloads\diabetesprediction.csv", "*.csv")]
    )

    if file_path:

        try:

            df = pd.read_csv(file_path)

            messagebox.showinfo(
                "Success",
                "Dataset Loaded Successfully!"
            )

        except Exception as e:

            messagebox.showerror(
                "Error",
                str(e)
            )

    else:

        messagebox.showerror(
            "Error",
            "Dataset not selected."
        )
        # =====================================================
#        ENTER VARIABLES PAGE
# =====================================================

def go_to_enter_variables_page():

    if df is None:
        messagebox.showerror("Error", "Please load the dataset first.")
        return

    root.withdraw()

    enter_vars_window = tk.Toplevel(root)
    enter_vars_window.title("Enter Variables")
    enter_vars_window.geometry("900x650")
    enter_vars_window.configure(bg=BG_COLOR)

    # ---------------- HEADER ---------------- #

    tk.Label(
        enter_vars_window,
        text="DIABETES PREDICTION SYSTEM",
        bg=HEADER_COLOR,
        fg="white",
        font=FONT_TITLE,
        pady=15
    ).pack(fill="x")

    tk.Label(
        enter_vars_window,
        text="Enter Model Variables",
        bg=BG_COLOR,
        fg=TITLE_COLOR,
        font=("Helvetica",18,"bold")
    ).pack(pady=25)

    # ---------------- DEPENDENT VARIABLE ---------------- #

    tk.Label(
        enter_vars_window,
        text="Enter Independent Variable",
        bg=BG_COLOR,
        fg=LABEL_COLOR,
        font=FONT_LABEL
    ).pack(pady=10)

    indep_entry = tk.Entry(
        enter_vars_window,
        width=60,
        font=FONT_ENTRY,
        bd=2,
        relief="solid",
        bg=ENTRY_BG
    ) 
    indep_entry.pack(pady=10)

    # ---------------- DEPENDENT VARIABLE ---------------- #

    tk.Label(
        enter_vars_window,
        text="Enter dependent Variables",
        bg=BG_COLOR,
        fg=LABEL_COLOR,
        font=FONT_SUBTITLE
    ).pack(pady=(20,5))

    dep_entry = tk.Entry(
        enter_vars_window,
        width=60,
        font=FONT_ENTRY,
        bd=2,
        relief="solid",
        bg=ENTRY_BG
    )

    dep_entry.pack(pady=10)

    # ---------------- SET VARIABLES ---------------- #

    def set_variables():

        global X
        global y
        global indep_selected

        dep = dep_entry.get().strip()
        print(df.columns.tolist())

        if dep == "":
            messagebox.showerror("Error", "Enter Dependent Variable")
            return

        if dep not in df.columns:
            messagebox.showerror("Error", "Invalid Dependent Variable")
            return

        indep_selected = [
            col for col in df.columns if col != dep]
        
        print("Dependent :", dep)
        print("Independent :", indep_selected)

        for col in ["gender", "smoking_history"]: 
            if col in df.columns:
                le = LabelEncoder()
                df[col] = le.fit_transform(df[col].astype(str))
        
        print(df["gender"].head())
        print(df[["gender","smoking_history"]].head())
        print(df.columns.tolist()) 
        print(indep_selected)
        print(df[indep_selected].dtypes) 
        print(df[indep_selected].head())
        print(df.head(5))
        print(df["gender"].unique()) 
        print(df["gender"].dtype)
        X = df[indep_selected].to_numpy(dtype=float)
        y=df[dep].to_numpy()
        
        print(df.dtypes)
        messagebox.showinfo(
            "Success",
            "Variables Set Successfully!"
        )

        enter_vars_window.destroy()
        print("Dependent:", dep)
        print("Independent:", indep_selected)

        go_to_algorithm_page()

    # ---------------- BUTTONS ---------------- #

    button_frame = tk.Frame(
        enter_vars_window,
        bg=BG_COLOR
    )

    button_frame.pack(pady=35)

    tk.Button(
        button_frame,
        text="Set Variables",
        width=18,
        height=2,
        bg=BUTTON_COLOR,
        fg="white",
        font=FONT_BUTTON,
        command=set_variables
    ).grid(row=0,column=0,padx=20)

    tk.Button(
        button_frame,
        text="Back",
        width=18,
        height=2,
        bg=BACK_COLOR,
        fg="white",
        font=FONT_BUTTON,
        command=lambda:[
            enter_vars_window.destroy(),
            root.deiconify()
        ]
    ).grid(row=0,column=1,padx=20)
    # =====================================================
#          ALGORITHM PAGE
# =====================================================

def go_to_algorithm_page():

    algo_window = tk.Toplevel(root)
    algo_window.title("Select Algorithm")
    algo_window.geometry("900x650")
    algo_window.configure(bg=BG_COLOR)

    tk.Label(
        algo_window,
        text="DIABETES PREDICTION SYSTEM",
        bg=HEADER_COLOR,
        fg="white",
        font=FONT_TITLE,
        pady=15
    ).pack(fill="x")

    tk.Label(
        algo_window,
        text="Select Machine Learning Algorithm",
        bg=BG_COLOR,
        fg=TITLE_COLOR,
        font=("Helvetica",18,"bold")
    ).pack(pady=40)

    tk.Button(
        algo_window,
        text="Logistic Regression",
        width=22,
        height=2,
        bg=BUTTON_COLOR,
        fg="white",
        font=FONT_BUTTON,
        command=lambda:[
            algo_window.destroy(),
            go_to_train_model_page()
        ]
    ).pack(pady=25)

    tk.Button(
        algo_window,
        text="Back",
        width=18,
        height=2,
        bg=BACK_COLOR,
        fg="white",
        font=FONT_BUTTON,
        command=lambda:[
            algo_window.destroy(),
            go_to_enter_variables_page()
        ]
    ).pack(pady=10)



# =====================================================
#          TRAIN MODEL PAGE
# =====================================================

def go_to_train_model_page():

    train_window = tk.Toplevel(root)
    train_window.title("Train Model")
    train_window.geometry("900x650")
    train_window.configure(bg=BG_COLOR)

    tk.Label(
        train_window,
        text="DIABETES PREDICTION SYSTEM",
        bg=HEADER_COLOR,
        fg="white",
        font=FONT_TITLE,
        pady=15
    ).pack(fill="x")

    tk.Label(
        train_window,
        text="Train Logistic Regression Model",
        bg=BG_COLOR,
        fg=TITLE_COLOR,
        font=("Helvetica",18,"bold")
    ).pack(pady=35)

    result_label = tk.Label(
        train_window,
        text="Model Not Trained",
        bg=BG_COLOR,
        fg="red",
        font=("Calibri",14,"bold")
    )
    result_label.pack(pady=20)

    def train_model():

        global scaler
        global classifier

        try:
            
            print(df.dtypes)
            print(type(X))
            print(X[:5])
            X_train, X_test, y_train, y_test = train_test_split(
                X,
                y,
                test_size=0.20,
                random_state=42
            )

            scaler = StandardScaler()

            X_train = scaler.fit_transform(X_train)
            X_test = scaler.transform(X_test)

            classifier = LogisticRegression(
                max_iter=3000,
                random_state=42
            )

            classifier.fit(X_train, y_train)

            y_pred = classifier.predict(X_test)

            accuracy = accuracy_score(y_test, y_pred)

            result_label.config(
                text=f"Model Trained Successfully\nAccuracy : {accuracy*100:.2f}%",
                fg="green"
            )

            messagebox.showinfo(
                "Success",
                f"Training Completed\n\nAccuracy : {accuracy*100:.2f}%"
            )

        except Exception as e:

            messagebox.showerror(
                "Error",
                str(e)
            )

    button_frame = tk.Frame(
        train_window,
        bg=BG_COLOR
    )

    button_frame.pack(pady=40)

    tk.Button(
        button_frame,
        text="Train Model",
        width=18,
        height=2,
        bg=SUCCESS_COLOR,
        fg="white",
        font=FONT_BUTTON,
        command=train_model
    ).grid(row=0,column=0,padx=20)

    tk.Button(
        button_frame,
        text="Next",
        width=18,
        height=2,
        bg=BUTTON_COLOR,
        fg="white",
        font=FONT_BUTTON,
        command=lambda:[
            train_window.destroy(),
            go_to_prediction_page()
        ]
    ).grid(row=0,column=1,padx=20)

    tk.Button(
        train_window,
        text="Back",
        width=18,
        height=2,
        bg=BACK_COLOR,
        fg="white",
        font=FONT_BUTTON,
        command=lambda:[
            train_window.destroy(),
            go_to_algorithm_page()
        ]
    ).pack(pady=15)
    # =====================================================
#              PREDICTION PAGE
# =====================================================

def go_to_prediction_page():

    prediction_window = tk.Toplevel(root)
    prediction_window.title("Prediction")
    prediction_window.geometry("900x650")
    prediction_window.configure(bg=BG_COLOR)

    # ---------------- HEADER ---------------- #

    tk.Label(
        prediction_window,
        text="DIABETES PREDICTION SYSTEM",
        bg=HEADER_COLOR,
        fg="white",
        font=FONT_TITLE,
        pady=15
    ).pack(fill="x")

    tk.Label(
        prediction_window,
        text="Enter Patient Details",
        bg=BG_COLOR,
        fg=TITLE_COLOR,
        font=("Helvetica",18,"bold")
    ).pack(pady=25)

    inputs = []

    # ---------------- INPUT FIELDS ---------------- #

    form_frame = tk.Frame(
        prediction_window,
        bg=BG_COLOR
    )

    form_frame.pack(pady=10) 
    print (indep_selected)
    for feature in indep_selected:

        tk.Label(
            form_frame,
            text=feature.replace("_"," ").title()+" :",
            font=("Calibri",13,"bold"),
            bg=BG_COLOR,
            fg=LABEL_COLOR,
            width=25,
            anchor="w"
        ).grid(
            row=len(inputs),
            column=0,
            padx=15,
            pady=8,
            sticky="w"
        )

        entry = tk.Entry(
            form_frame,
            width=30,
            font=FONT_ENTRY,
            bd=2,
            relief="solid",
            bg=ENTRY_BG
        )

        entry.grid(
            row=len(inputs),
            column=1,
            padx=15,
            pady=8
        )

        inputs.append(entry)

    # ---------------- PREDICT ---------------- #

    def predict():

        try:

            values = [] 
            for feature, entry in zip(indep_selected, inputs): 
                value = entry.get().strip() 
                if feature == "gender": 
                    if value.lower() == "male": 
                        value = 1 
                    elif value.lower() == "female": 
                        value = 0 
                    else: 
                        value = float(value) 
                elif feature == "smoking_history": 
                    mapping = {
                        "never": 0,
                        "no info": 1,
                        "former": 2,
                        "current": 3,
                        "not current": 4,
                        "ever": 5 
                        } 
                        
                    if value.lower() in mapping: 
                            value = mapping[value.lower()]
                    else:
                        value = float(value) 
                else: 
                    value = float(value)

            values.append(value)   # ✅ இது for loop-க்குள்ள இருக்கணும்

            values = np.array(values).reshape(1, -1)
            values = scaler.transform(values)
            prediction = classifier.predict(values)

            if prediction[0] == 1:

                messagebox.showinfo(
                    "Prediction Result",
                    "🩺 Prediction : DIABETES DETECTED"
                )

            else:

                messagebox.showinfo(
                    "Prediction Result",
                    "✅ Prediction : NO DIABETES"
                )

        except ValueError:

            messagebox.showerror(
                "Error",
                "Please enter valid numeric values."
            )

    # ---------------- BUTTONS ---------------- #

    button_frame = tk.Frame(
        prediction_window,
        bg=BG_COLOR
    )

    button_frame.pack(pady=35)

    tk.Button(
        button_frame,
        text="Predict",
        width=18,
        height=2,
        bg=SUCCESS_COLOR,
        fg="white",
        font=FONT_BUTTON,
        command=predict
    ).grid(row=0,column=0,padx=20)

    tk.Button(
        button_frame,
        text="Back",
        width=18,
        height=2,
        bg=BACK_COLOR,
        fg="white",
        font=FONT_BUTTON,
        command=lambda:[
            prediction_window.destroy(),
            go_to_train_model_page()
        ]
    ).grid(row=0,column=1,padx=20)

    tk.Button(
        button_frame,
        text="Exit",
        width=18,
        height=2,
        bg="#DC2626",
        fg="white",
        font=FONT_BUTTON,
        command=prediction_window.destroy
    ).grid(row=0,column=2,padx=20)
    # =====================================================
#                  MAIN WINDOW
# =====================================================

root = tk.Tk()

root.title("Diabetes Prediction System")

root.geometry("900x650")
root.resizable(False, False)
root.configure(bg=BG_COLOR)

# ---------------- HEADER ---------------- #

header = tk.Frame(
    root,
    bg=HEADER_COLOR,
    height=100
)

header.pack(fill="x")

# ---------------- TITLE ---------------- #

tk.Label(
    header,
    text="🩺 DIABETES PREDICTION SYSTEM",
    bg=HEADER_COLOR,
    fg="white",
    font=("Times New Roman", 24, "bold")
).place(x=120, y=20)

tk.Label(
    header,
    text="Smart Prediction • Better Health",
    bg=HEADER_COLOR,
    fg="white",
    font=("Calibri", 13)
).place(x=122, y=60)

# ---------------- BODY ---------------- #

body = tk.Frame(
    root,
    bg=BG_COLOR
)

body.pack(expand=True)

tk.Label(
    body,
    text="Machine Learning Based Diabetes Prediction",
    font=("Helvetica", 20, "bold"),
    bg=BG_COLOR,
    fg=TITLE_COLOR
).pack(pady=40)

tk.Label(
    body,
    text="Load the dataset and follow the steps to train\n"
         "the Logistic Regression model and predict diabetes.",
    font=("Calibri", 13),
    bg=BG_COLOR,
    fg="#374151",
    justify="center"
).pack(pady=10)

# ---------------- BUTTONS ---------------- #

tk.Button(
    body,
    text="📂 Load Dataset",
    width=22,
    height=2,
    bg=BUTTON_COLOR,
    fg="white",
    font=FONT_BUTTON,
    command=load_dataset
).pack(pady=20)

tk.Button(
    body,
    text="➡ Next",
    width=22,
    height=2,
    bg=SUCCESS_COLOR,
    fg="white",
    font=FONT_BUTTON,
    command=go_to_enter_variables_page
).pack(pady=10)

# ---------------- FOOTER ---------------- #

tk.Label(
    root,
    text="Developed using Python • Tkinter • Scikit-Learn",
    bg=BG_COLOR,
    fg="gray",
    font=("Calibri", 10)
).pack(side="bottom", pady=10)

root.mainloop()
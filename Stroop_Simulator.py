import tkinter as tk
from tkinter import ttk
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import threading
import time

# ==========================================
# 1. The AI Model & Training (Runs instantly on startup)
# ==========================================
torch.manual_seed(42)


class SimpleStroopModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.hidden = nn.Linear(4, 8)
        self.output = nn.Linear(8, 2)

    def forward(self, color, shape):
        x = torch.cat((color, shape), dim=1)
        x = torch.relu(self.hidden(x))
        x = self.output(x)
        return torch.softmax(x, dim=1)


model = SimpleStroopModel()
optimizer = torch.optim.Adam(model.parameters(), lr=0.1)
loss_fn = nn.MSELoss()

#It was mentioned in the paper that the model was trained on normal conditions only
normal_male = (torch.tensor([[1.0, 0.0]]), torch.tensor([[1.0, 0.0]]))
normal_female = (torch.tensor([[0.0, 1.0]]), torch.tensor([[0.0, 1.0]]))
shape_only_male = (torch.tensor([[0.0, 0.0]]), torch.tensor([[1.0, 0.0]]))
#In the paper the model was trained on this condition too, but I decided to remove it
#from the loss function calculation to add more uncertainty to the model's predictions in the later phases of the simulation
#shape_only_female = (torch.tensor([[0.0, 0.0]]), torch.tensor([[0.0, 1.0]]))

#The number of epochs was not mentioned in the paper,
#So I started with 1000 and reduced it until I found out that
# even 10 epochs is  enough with lr = 0.1 to learn these simple conditions
for epoch in range(10):
    optimizer.zero_grad()
    loss = (loss_fn(model(*normal_male), torch.tensor([[1.0, 0.0]])) +
            loss_fn(model(*normal_female), torch.tensor([[0.0, 1.0]])) +
            loss_fn(model(*shape_only_male), torch.tensor([[1.0, 0.0]])))
    loss.backward()
    optimizer.step()


# ==========================================
# 2. The Desktop App (GUI)
# ==========================================
class StroopApp:
    def __init__(self, root):
        self.root = root
        self.root.title("AI Stroop Effect Simulator")
        self.root.geometry("800x600")
        control_frame = tk.Frame(root)
        control_frame.pack(pady=10)

        tk.Label(control_frame, text="Select Color:", font=("Arial", 12)).grid(row=0, column=0, padx=5)
        self.color_var = tk.StringVar(value="Red")
        ttk.Combobox(control_frame, textvariable=self.color_var, values=["Blue", "Red"], state="readonly").grid(row=0,
                                                                                                                column=1,
                                                                                                                padx=5)

        tk.Label(control_frame, text="Select Shape:", font=("Arial", 12)).grid(row=0, column=2, padx=5)
        self.shape_var = tk.StringVar(value="Male")
        ttk.Combobox(control_frame, textvariable=self.shape_var, values=["Male", "Female"], state="readonly").grid(
            row=0, column=3, padx=5)

        self.run_btn = tk.Button(control_frame, text="Run Simulation", font=("Arial", 12, "bold"), bg="#4CAF50",
                                 fg="white", command=self.start_simulation)
        self.run_btn.grid(row=0, column=4, padx=15)

        # --- Status Dashboard ---
        status_frame = tk.Frame(root)
        status_frame.pack(pady=10)

        self.time_label = tk.Label(status_frame, text="Time Step: 0", font=("Arial", 14))
        self.time_label.grid(row=0, column=0, padx=20)

        self.pred_label = tk.Label(status_frame, text="Current Prediction: None", font=("Arial", 14, "bold"))
        self.pred_label.grid(row=0, column=1, padx=20)

        # --- Matplotlib Plot ---
        self.fig, self.ax = plt.subplots(figsize=(8, 4))
        self.canvas = FigureCanvasTkAgg(self.fig, master=root)
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

        self.setup_plot()

    def setup_plot(self):
        self.ax.clear()
        self.ax.set_xlim(0, 750)
        self.ax.set_ylim(-0.05, 1.05)
        self.ax.set_title("Real-Time AI Confidence", fontsize=14)
        self.ax.set_xlabel("Time Steps")
        self.ax.set_ylabel("Confidence")
        self.ax.grid(True)

        # Draw the phase boundaries
        self.ax.axvline(x=250, color='gray', linestyle=':', label="Shape Arrives")
        self.ax.axvline(x=500, color='black', linestyle=':', label="Color Fades")
        self.ax.legend(loc="upper right")

        self.line_male, = self.ax.plot([], [], label="Male Pred", color='blue', lw=2)
        self.line_female, = self.ax.plot([], [], label="Female Pred", color='red', linestyle='--', lw=2)
        self.canvas.draw()

    def start_simulation(self):
        self.run_btn.config(state=tk.DISABLED)
        self.setup_plot()

        # Map UI selections to Tensors
        color_tensor = torch.tensor([[1.0, 0.0]]) if self.color_var.get() == "Blue" else torch.tensor([[0.0, 1.0]])
        shape_tensor = torch.tensor([[1.0, 0.0]]) if self.shape_var.get() == "Male" else torch.tensor([[0.0, 1.0]])
        empty_tensor = torch.tensor([[0.0, 0.0]])

        # Run the animation in a separate thread so the GUI doesn't freeze
        threading.Thread(target=self.animate_plot, args=(color_tensor, shape_tensor, empty_tensor), daemon=True).start()

    def animate_plot(self, true_color, true_shape, empty):
        male_data, female_data, time_data = [], [], []

        for t in range(750):
            # The 3 Biological Phases
            if t < 250:
                pred = model(true_color, empty)
            elif t < 500:
                pred = model(true_color, true_shape)
            else:
                pred = model(empty, true_shape)

            conf_male = pred[0][0].item()
            conf_female = pred[0][1].item()

            male_data.append(conf_male)
            female_data.append(conf_female)
            time_data.append(t)

            # Update UI safely every 5 steps to keep the animation smooth
            if t % 5 == 0 or t == 749:
                current_pred_text = "MALE" if conf_male > conf_female else "FEMALE"
                current_pred_color = "blue" if conf_male > conf_female else "red"

                # Update the text labels
                self.time_label.config(text=f"Time Step: {t}")
                self.pred_label.config(text=f"Current Prediction: {current_pred_text}", fg=current_pred_color)

                # Update the plot lines
                self.line_male.set_data(time_data, male_data)
                self.line_female.set_data(time_data, female_data)
                self.canvas.draw()

                # Control the speed of the animation
                time.sleep(0.02)

        self.run_btn.config(state=tk.NORMAL)


# Run the Application
root = tk.Tk()
app = StroopApp(root)
root.mainloop()
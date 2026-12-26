"""Desktop controls for a single race. Run predict.py from the project root."""
from concurrent.futures import ThreadPoolExecutor
import tkinter as tk
from tkinter import ttk, messagebox
import os


def launch(index, predict, describe, save):
    root = tk.Tk()
    root.title("F1CAST  |  Race predictor")
    root.geometry("990x790")
    root.minsize(830, 535)
    bg, panel, fg, muted, mint = "#0b1423", "#162438", "#f4f7fb", "#b3c5da", "#60e4c5"
    root.configure(bg=bg)
    root.option_add("*Font", "{Segoe UI} 11")
    style = ttk.Style()
    style.theme_use("clam")
    style.configure("Treeview", background=panel, fieldbackground=panel, foreground=fg,
                    borderwidth=0, rowheight=25, font=("Segoe UI", 10))
    style.configure("Treeview.Heading", background="#253b55", foreground=fg,
                    font=("Segoe UI", 10, "bold"), padding=6)
    style.map("Treeview.Heading", background=[("active", "#253b55")])
    style.map("Treeview", background=[("selected", "#28545e")])
    style.configure("TCombobox", padding=6)
    style.map("TCombobox", fieldbackground=[("readonly", "#f4f7fb")],
              foreground=[("readonly", bg)])
    pool = ThreadPoolExecutor(max_workers=1)
    box = tk.Frame(root, bg=bg)
    box.pack(fill="both", expand=True, padx=25, pady=16)
    box.columnconfigure(1, weight=1)
    box.rowconfigure(5, weight=1)

    def label(text, size=11, color=fg):
        return tk.Label(box, text=text, bg=bg, fg=color, font=("Segoe UI", size, "bold"), anchor="w")

    label("F1CAST   /   Race predictor", 19).grid(row=0, columnspan=3, sticky="w", pady=(0, 10))
    label("Season", 10, muted).grid(row=1, column=0, sticky="w")
    label("Grand Prix", 10, muted).grid(row=1, column=1, sticky="w")
    seasons = sorted(set(index.index.get_level_values(0)), reverse=True)
    season = ttk.Combobox(box, values=seasons, state="readonly", width=9)
    season.grid(row=2, column=0, padx=(0, 14))
    season.current(0)
    race = ttk.Combobox(box, state="readonly", width=45)
    race.grid(row=2, column=1, sticky="ew", padx=(0, 14))
    status = label("", 11, mint)
    status.grid(row=3, columnspan=3, sticky="ew", pady=(12, 2))
    info = label("", 10, muted)
    info.grid(row=4, columnspan=3, sticky="ew", pady=(0, 10))
    holder = tk.Frame(box, bg=panel)
    holder.grid(row=5, columnspan=3, sticky="nsew")
    headings = ["Predicted finish", "Code", "Driver", "Constructor", "Grid", "DNF risk"]
    table = ttk.Treeview(holder, columns=headings, show="headings", selectmode="browse")
    scroll = ttk.Scrollbar(holder, orient="vertical", command=table.yview)
    table.configure(yscrollcommand=scroll.set)
    scroll.pack(side="right", fill="y")
    table.pack(fill="both", expand=True)
    for i, (name, width) in enumerate(zip(headings, [130, 80, 200, 180, 75, 95])):
        anchor = "w" if i in (2, 3) else "center"
        table.heading(name, text=name, anchor=anchor)
        table.column(name, width=width, anchor=anchor, minwidth=60)
    table.tag_configure("odd", background="#122033")
    table.tag_configure("podium", foreground=mint)
    footer = label("The models refit on earlier races only. DNF probabilities are estimates.", 10, muted)
    footer.grid(row=6, columnspan=2, sticky="w", pady=(10, 0))
    export = ttk.Button(box, text="Open saved CSV", state="disabled")
    export.grid(row=6, column=2, sticky="e", pady=(10, 0))
    choices = []

    def selection(event=None):
        table.delete(*table.get_children())
        export.configure(state="disabled")
        key = choices[race.current()]
        pos = index.index.get_loc(key)
        last = index.index[pos-1]
        status.configure(text=f"{index.loc[key, 'name']}   /   {index.loc[key, 'date']}")
        info.configure(text=f"Training will use {pos} races from 2014 R1 through {last[0]} R{last[1]}.")

    def choose_season(event=None):
        choices[:] = [k for k in index.index[1:] if k[0] == int(season.get())]
        race.configure(values=[f"R{r:02d}    {index.loc[(y,r), 'name']}" for y,r in choices])
        race.current(choices.index((2026, 4)) if (2026, 4) in choices else 0)
        selection()

    def finish(job):
        if not job.done():
            root.after(80, finish, job)
            return
        season.configure(state="readonly")
        race.configure(state="readonly")
        button.configure(state="normal", text="Predict race")
        try:
            summary, result = job.result()
            path = save(summary, result)
            for row in result.itertuples():
                rank = row.predicted_rank
                tags = ("podium",) if rank <= 3 else ("odd",) if rank % 2 else ()
                table.insert("", "end", values=(rank, row.code, row.driver.replace("_"," ").title(),
                             row.team.replace("_"," ").title(), row.grid if row.grid < 23 else "Pit / N/A",
                             f"{row.dnf_probability:.1%}"), tags=tags)
            info.configure(text=describe(summary))
            export.configure(state="normal", command=lambda: os.startfile(str(path)))
        except Exception as exc:
            info.configure(text="Prediction failed. Check the dataset and selected round.")
            messagebox.showerror("F1CAST", str(exc), parent=root)

    def run():
        selection()
        key = choices[race.current()]
        for widget in (season, race, button):
            widget.configure(state="disabled")
        button.configure(text="Training...")
        root.after(80, finish, pool.submit(predict, *key))

    button = tk.Button(box, text="Predict race", bg=mint, fg=bg, font=("Segoe UI", 11, "bold"),
                       activebackground="#9aefdc", relief="flat", cursor="hand2", width=15, command=run)
    button.grid(row=2, column=2, sticky="ns")
    season.bind("<<ComboboxSelected>>", choose_season)
    race.bind("<<ComboboxSelected>>", selection)
    choose_season()
    root.mainloop()
    pool.shutdown(wait=False)


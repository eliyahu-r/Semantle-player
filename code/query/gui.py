import os
import csv
import tkinter as tk
from tkinter import ttk, messagebox, colorchooser
from tkinter.scrolledtext import ScrolledText
import threading
import retriever
from generateQuery_Gemma import chat_directly_with_gemma, chat_with_gemma
from generateQuery_Llama import chat_directly_with_llama, chat_with_llama
from api_gpt import ask_llm

llama_type = 1
gemma_type = 2
gpt_type = 3


def get_next_query_index():
    base_dir = "../../results"
    os.makedirs(base_dir, exist_ok=True)
    existing = [d for d in os.listdir(base_dir) if d.startswith("query_")]
    indices = [int(d.split("_")[1]) for d in existing if d.split("_")[1].isdigit()]
    return max(indices, default=0) + 1


def get_answer_for_rag(LLM_type, context, query):
    """Two-stage RAG processing to reduce CPU load"""
    rag_prompt = f"""Instruction: Answer the query using ONLY the following context.
If the answer isn't in the context, say "I don't know".

Context:
{context}

Question: {query}

Answer:"""

    print("🔄 Processing RAG response (this may take a while on CPU)...")
    return chat_directly_with_LLM(LLM_type, rag_prompt)


def chat_directly_with_LLM(LLM_type, prompt):
    """Direct LLM call with error handling"""
    try:
        if LLM_type == llama_type:
            return chat_directly_with_llama(prompt)
        elif LLM_type == gemma_type:
            return chat_directly_with_gemma(prompt)
        elif LLM_type == gpt_type:
            return ask_llm("give me an answer", prompt)
        return "Error: Invalid LLM type specified"
    except Exception as e:
        return f"LLM Processing Error: {str(e)}"


def chat_with_LLM(LLM_type, prompt, query):
    try:
        if LLM_type == llama_type:
            return chat_with_llama(prompt, query)
        elif LLM_type == gemma_type:
            return chat_with_gemma(prompt, query)
        elif LLM_type == gpt_type:
            return ask_llm(prompt, query)
        return "Error: Invalid LLM type specified"
    except Exception as e:
        return f"LLM Processing Error: {str(e)}"


def run_llm_in_background(combined_result, query, query_dirname, app, llm_type):
    try:
        app.result_box.insert(tk.END, "\n\n🧠 Processing with LLM (this may take a while)...")
        app.result_box.update()

        rag_answer = chat_with_LLM(llm_type, combined_result, query)
        app.root.after(0, lambda: update_result_box(app, rag_answer, query, query_dirname))

    except Exception as e:
        app.root.after(0, lambda: messagebox.showerror(
            "Processing Error",
            f"RAG pipeline failed:\n{str(e)}"
        ))


def update_result_box(app, final_output, query, query_dirname):
    full_output = f"Your query is: {query}\n\nSaved to: {query_dirname}\n\nLLM Response:\n{final_output}"
    app.result_box.delete(1.0, tk.END)
    app.result_box.insert(tk.END, full_output)
    app.result_box.see(tk.END)
    app.root.update()

    output_dir = os.path.join("../../results", query_dirname)
    llm_file_path = os.path.join(output_dir, "llm_response.txt")
    with open(llm_file_path, "w", encoding="utf-8") as f:
        f.write(f"Query: {query}\n\n")
        f.write("LLM Response:\n")
        f.write(final_output)


def show_llm_selection_dialog(app):
    def on_submit():
        selected = llm_var.get().lower()
        if selected not in ["llama", "gemma", "gpt"]:
            messagebox.showwarning("Invalid Selection", "Please select a valid LLM option")
            return

        llm_type = {
            "llama": llama_type,
            "gemma": gemma_type,
            "gpt": gpt_type
        }[selected]

        dialog.destroy()
        expand_llm(app, llm_type)

    dialog = tk.Toplevel(app.root)
    dialog.title("Select LLM Model")
    dialog.geometry("350x200")
    dialog.resizable(False, False)
    dialog.grab_set()

    main_frame = ttk.Frame(dialog)
    main_frame.pack(padx=10, pady=10, fill=tk.BOTH, expand=True)

    ttk.Label(main_frame, text="Choose which LLM to use:").pack(pady=(10, 5))

    llm_var = tk.StringVar(value="llama")

    options_frame = ttk.Frame(main_frame)
    options_frame.pack(pady=5)

    ttk.Radiobutton(
        options_frame,
        text="🦙 Llama (Local)",
        variable=llm_var,
        value="llama"
    ).pack(anchor=tk.W, padx=20, pady=2)

    ttk.Radiobutton(
        options_frame,
        text="💎 Gemma (Local)",
        variable=llm_var,
        value="gemma"
    ).pack(anchor=tk.W, padx=20, pady=2)

    ttk.Radiobutton(
        options_frame,
        text="🤖 GPT (API)",
        variable=llm_var,
        value="gpt"
    ).pack(anchor=tk.W, padx=20, pady=2)

    button_frame = ttk.Frame(main_frame)
    button_frame.pack(pady=(10, 0))

    ttk.Button(
        button_frame,
        text="🚀 Submit",
        command=on_submit
    ).pack(pady=5)


def expand_llm(app, llm_type=None):
    if llm_type is None:
        return show_llm_selection_dialog(app)

    app.result_box.delete(1.0, tk.END)
    app.result_box.insert(tk.END, "🧩 Preparing context for LLM...")
    app.result_box.update()

    if not hasattr(app, "last_results") or not app.last_results:
        messagebox.showwarning("Warning", "Please perform a search first.")
        return

    context_parts = []
    for method in ["bm25", "w2v", "combined"]:
        if results := app.last_results.get(method):
            context_parts.extend(res['text'] for res in results)
            if method != "combined":
                context_parts.append("---------------------------")

    combined_result = "\n".join(context_parts)
    query = getattr(app, "last_query", "")
    query_dirname = getattr(app, "last_query_dirname", "")

    if not query or not query_dirname:
        messagebox.showwarning("Warning", "Missing query or folder reference.")
        return

    threading.Thread(
        target=run_llm_in_background,
        args=(combined_result, query, query_dirname, app, llm_type),
        daemon=True
    ).start()


def add_context_menu(widget):
    menu = tk.Menu(widget, tearoff=0)
    menu.add_command(label="Cut", command=lambda: widget.event_generate("<<Cut>>"))
    menu.add_command(label="Copy", command=lambda: widget.event_generate("<<Copy>>"))
    menu.add_command(label="Paste", command=lambda: widget.event_generate("<<Paste>>"))

    def show_menu(event):
        menu.tk_popup(event.x_root, event.y_root)

    widget.bind("<Button-3>", show_menu)


def setup_styles():
    style = ttk.Style()
    style.theme_use('clam')
    style.configure('TButton', font=('Segoe UI', 11))
    style.configure('Dark.TButton', font=('Segoe UI', 11), background="#333333", foreground="white")
    style.configure('TLabel', font=('Segoe UI', 12), background="#f0f2f5")
    style.configure('TEntry', font=('Segoe UI', 12))


class RAG:
    def __init__(self, root):
        self.result_box = None
        self.llm_button = None
        self.exit_button = None
        self.query_entry = None
        self.search_button = None
        self.query_label = None
        self.dark_mode_button = None
        self.color_button = None
        self.clear_query_button = None
        self.topk_slider = None
        self.last_results = None
        self.last_query = ""
        self.last_query_dirname = ""

        self.root = root
        self.root.title("Retrieval Augmented Generation GUI")
        self.root.geometry("900x650")
        self.root.configure(bg="#f0f2f5")

        self.dark_mode = False
        setup_styles()
        self.create_widgets()

    def toggle_dark_mode(self):
        self.dark_mode = not self.dark_mode
        bg = "#1e1e1e" if self.dark_mode else "#f0f2f5"
        fg = "#ffffff" if self.dark_mode else "#000000"
        self.root.configure(bg=bg)
        self.query_label.configure(background=bg, foreground=fg)
        self.query_entry.configure(background=bg, foreground=fg, insertbackground=fg)
        self.result_box.configure(bg=bg, fg=fg, insertbackground=fg)
        self.topk_slider.configure(bg=bg, fg=fg, highlightbackground=bg,
                                   troughcolor="#444444" if self.dark_mode else "#d9d9d9")
        style = ttk.Style()
        style.configure('Dark.TFrame', background=bg)
        style.configure('Light.TFrame', background=bg)
        style.configure('Dark.TButton', background="#333333", foreground="white")
        style.configure('TButton', background=bg, foreground=fg)
        frame_style = 'Dark.TFrame' if self.dark_mode else 'Light.TFrame'

        for frame in [self.search_button.master, self.llm_button.master,
                      self.color_button.master, self.clear_query_button.master,
                      self.dark_mode_button.master, self.exit_button.master]:
            frame.configure(style=frame_style)
        button_style = 'Dark.TButton' if self.dark_mode else 'TButton'

        for button in [self.search_button, self.llm_button, self.dark_mode_button,
                       self.exit_button, self.color_button, self.clear_query_button]:
            button.configure(style=button_style)

    def choose_color(self):
        color = colorchooser.askcolor(title="Choose background color")
        if color[1]:
            chosen_color = color[1]

            self.root.configure(bg=chosen_color)
            self.query_label.configure(background=chosen_color)
            self.result_box.configure(bg=chosen_color)
            self.query_entry.configure(bg=chosen_color)
            self.topk_slider.configure(bg=chosen_color, highlightbackground=chosen_color, troughcolor=chosen_color)

            style = ttk.Style()
            style.configure('Colored.TFrame', background=chosen_color)

            for frame in [self.search_button.master, self.llm_button.master,
                          self.color_button.master, self.clear_query_button.master,
                          self.dark_mode_button.master, self.exit_button.master]:
                frame.configure(style='Colored.TFrame')

            style.configure('Colored.TButton', background=chosen_color)

            for button in [self.search_button, self.llm_button, self.dark_mode_button,
                           self.exit_button, self.color_button, self.clear_query_button]:
                button.configure(style='Colored.TButton')

    def clear_query(self):
        self.query_entry.delete(0, tk.END)
        self.result_box.delete(1.0, tk.END)
        self.result_box.insert(tk.END, "")
        self.result_box.update()
        self.topk_slider.set(5)
        self.root.title("Retrieval Augmented Generation GUI")

        default_bg = "#f0f2f5"
        default_fg = "#000000"
        self.dark_mode = False

        self.root.configure(bg=default_bg)
        self.query_label.configure(background=default_bg, foreground=default_fg)
        self.result_box.configure(bg=default_bg, fg=default_fg, insertbackground=default_fg)
        self.query_entry.configure(bg=default_bg, fg=default_fg, insertbackground=default_fg)
        self.topk_slider.configure(bg=default_bg, fg=default_fg, highlightbackground=default_bg, troughcolor="#d9d9d9")

        style = ttk.Style()
        style.configure('TFrame', background=default_bg)
        style.configure('TButton', background=default_bg, foreground=default_fg)

        for f in [self.search_button.master, self.llm_button.master,
                  self.color_button.master, self.clear_query_button.master,
                  self.dark_mode_button.master, self.exit_button.master]:
            f.configure(style='TFrame')

        for b in [self.search_button, self.llm_button, self.dark_mode_button,
                  self.exit_button, self.color_button, self.clear_query_button]:
            b.configure(style='TButton')

    def create_widgets(self):
        self.query_label = ttk.Label(self.root, text="Enter your query:")
        self.query_label.pack(pady=(20, 5))

        self.query_entry = tk.Entry(self.root, font=("Segoe UI", 12), width=80)
        self.query_entry.pack(pady=5)
        add_context_menu(self.query_entry)

        self.topk_slider = tk.Scale(self.root, from_=1, to=10, orient="horizontal", label="Top K Results")
        self.topk_slider.set(5)
        self.topk_slider.pack(pady=(0, 10))

        btn_frame1 = ttk.Frame(self.root)
        btn_frame1.pack(pady=5)

        self.search_button = ttk.Button(btn_frame1, text="🔍 Search", command=self.run_search)
        self.search_button.grid(row=0, column=0, padx=5)

        self.llm_button = ttk.Button(btn_frame1, text="🤖 Ask LLM", command=lambda: expand_llm(self))
        self.llm_button.grid(row=0, column=1, padx=5)

        btn_frame2 = ttk.Frame(self.root)
        btn_frame2.pack(pady=5)

        self.color_button = ttk.Button(btn_frame2, text="🎨 Pick Color", command=self.choose_color)
        self.color_button.grid(row=0, column=0, padx=5)

        self.clear_query_button = ttk.Button(btn_frame2, text="🧹 Clear", command=self.clear_query)
        self.clear_query_button.grid(row=0, column=1, padx=5)

        btn_frame3 = ttk.Frame(self.root)
        btn_frame3.pack(pady=5)

        self.dark_mode_button = ttk.Button(btn_frame3, text="🌙 Dark Mode", command=self.toggle_dark_mode)
        self.dark_mode_button.grid(row=0, column=0, padx=5)

        self.exit_button = ttk.Button(btn_frame3, text="❌ Exit", command=self.root.quit)
        self.exit_button.grid(row=0, column=1, padx=5)

        self.result_box = ScrolledText(self.root, height=25, font=("Consolas", 11))
        self.result_box.pack(padx=10, pady=10, fill=tk.BOTH, expand=True)
        add_context_menu(self.result_box)

    def classify_query_source(self):
        journalistic_prefixes = ['AJ', 'BBC', 'JP', 'NYT']
        total_files = 0
        journalistic_count = 0

        for method_results in self.last_results.values():
            for res in method_results:
                total_files += 1
                filename = res['filename']
                if any(filename.startswith(prefix) for prefix in journalistic_prefixes):
                    journalistic_count += 1

        if total_files == 0:
            return None

        if journalistic_count / total_files >= 0.5:
            return "🗞️ Smart agent classified this query as *journalistic* based on the sources."
        else:
            return "🏥 Smart agent classified this query as *medical* based on the sources."

    def run_search(self):
        query = self.query_entry.get().strip()
        if not query:
            messagebox.showwarning("Warning", "Please enter a query.")
            return

        top_k = self.topk_slider.get()
        index = get_next_query_index()
        output_dir = os.path.join("../../results", f"query_{index}")
        os.makedirs(output_dir, exist_ok=True)

        with open(os.path.join(output_dir, "query.txt"), "w", encoding="utf-8") as f:
            f.write(query)

        self.result_box.delete(1.0, tk.END)
        all_results_texts = []
        csv_path = os.path.join(output_dir, "all_results.csv")
        csv_fields = ["method", "rank", "score", "filename", "text"]
        csv_rows = []
        cached_results = {}

        for method in ["bm25", "w2v", "combined"]:
            self.result_box.insert(tk.END, f"📌 {method.upper()} Method Results:\n\n")
            print("\t", "---" * 5, method.upper(), "METHOD RESULTS", "---" * 5)

            if method == "bm25":
                results = retriever.search_bm25(query, top_k)
            elif method == "w2v":
                results = retriever.search_w2v(query, top_k)
            else:
                results = retriever.search_combined(query, top_k)

            cached_results[method] = results

            with open(os.path.join(output_dir, f"{method}_results.txt"), "w", encoding="utf-8") as f:
                for i, res in enumerate(results, 1):
                    text_snippet = res['text'][:200].replace('\n', ' ').strip()
                    full_entry = f"#{i} | Score: {res['score']:.4f} | File: {res['filename']}\n{res['text']}\n"
                    print(full_entry)
                    self.result_box.insert(tk.END, "• " + text_snippet + "\n\n")
                    self.result_box.update()
                    f.write(res['text'] + "\n\n")
                    all_results_texts.append(res['text'])
                    csv_rows.append([method, i, res['score'], res['filename'], res['text']])
            if method != "combined":
                all_results_texts.append("---------------------------")
                self.result_box.insert(tk.END, "\n\n")
            print("\n")
            self.result_box.update()
        with open(os.path.join(output_dir, "all_results.txt"), "w", encoding="utf-8") as f:
            f.write("\n\n".join(all_results_texts))

        with open(csv_path, "w", encoding="utf-8", newline='') as csvfile:
            writer = csv.writer(csvfile)
            writer.writerow(csv_fields)
            writer.writerows(csv_rows)

        self.last_results = cached_results
        self.last_query = query
        self.last_query_dirname = f"query_{index}"
        classification = self.classify_query_source()
        if classification:
            decorated = "\n" + "=" * 80 + "\n" + classification + "\n" + "=" * 80 + "\n\n"
            self.result_box.insert("1.0", decorated)
            self.result_box.update()

        self.root.title(f"Your query was saved to file: query_{index}")
        self.root.after(7000, lambda: self.root.title("Retrieval Augmented Generation GUI"))


if __name__ == "__main__":
    t = tk.Tk()
    app = RAG(t)
    t.lift()
    t.attributes('-topmost', True)
    t.after_idle(t.attributes, '-topmost', False)
    t.mainloop()
"""Small Tk building blocks for the desktop workspace. No external theme or image files."""
from __future__ import annotations

import sys
import tkinter as tk
from tkinter import ttk

FONT = {"win32": "Yu Gothic UI", "darwin": "Hiragino Sans"}.get(sys.platform, "Noto Sans CJK JP")
C = {
    "bg": "#0b111b", "panel": "#111b29", "panel_alt": "#142031", "panel_soft": "#1c2b40",
    "border": "#233247", "border_soft": "#344962", "input": "#0e1725",
    "text": "#f2f6fd", "muted": "#9cadc5", "text_secondary": "#c6d4e7",
    "accent": "#63ddda", "accent_soft": "#98f2ee", "accent_dim": "#16373f", "ink": "#09242c",
    "success": "#63dfad", "danger": "#ff8593", "warning": "#f7c477",
    "hodl": "#f7c477", "price": "#7bb5ff", "lilac": "#b2a0ff",
}


def dp(widget, px):
    return round(px * widget.winfo_toplevel().ui_scale)


def font(widget, px=14, weight="normal"):
    return (FONT, -dp(widget, px), weight)


def setup_theme(root):
    """Measure geometry and text in the same units, including 125/150% Windows displays."""
    root.ui_scale = max(1.0, root.winfo_fpixels("1i") / 96)
    p = lambda n: dp(root, n)
    style = ttk.Style(root)
    style.theme_use("clam")
    style.configure(".", font=font(root), foreground=C["text"], background=C["panel"],
                    troughcolor=C["bg"], bordercolor=C["border"], lightcolor=C["border"],
                    darkcolor=C["border"], focuscolor=C["accent"])
    root.option_add("*Font", font(root))
    root.option_add("*TCombobox*Listbox.background", C["input"])
    root.option_add("*TCombobox*Listbox.foreground", C["text"])
    root.option_add("*TCombobox*Listbox.selectBackground", C["accent_dim"])
    root.option_add("*TCombobox*Listbox.selectForeground", C["accent_soft"])
    for name, bg, fg, hover, border, size, pad in (
        ("TButton", C["panel_soft"], C["text"], "#2a405a", C["border_soft"], 14, (13, 7)),
        ("Primary.TButton", C["accent"], C["ink"], "#93f3eb", C["accent"], 15, (16, 10)),
        ("Small.TButton", C["panel_soft"], C["text"], "#2a405a", C["border_soft"], 13, (11, 5)),
        ("Link.TButton", C["panel"], C["accent"], C["accent_dim"], C["panel"], 13, (5, 4)),
        ("Quiet.TButton", C["panel"], C["text_secondary"], C["panel_soft"], C["panel"], 14, (8, 7)),
        ("Tab.TButton", C["panel"], C["muted"], C["panel_soft"], C["panel"], 15, (14, 12)),
        ("Current.TButton", C["panel"], C["accent"], C["panel_soft"], C["panel"], 15, (14, 12)),
        ("Section.TButton", C["panel"], C["text"], C["panel_soft"], C["panel"], 14, (1, 8)),
        ("Segment.TButton", C["panel"], C["text_secondary"], C["panel_soft"], C["panel"], 14, (10, 6)),
        ("Selected.TButton", C["accent_dim"], C["accent_soft"], "#214852", C["accent_dim"], 14, (10, 6)),
    ):
        style.configure(name, background=bg, foreground=fg, bordercolor=border,
                        lightcolor=bg, darkcolor=bg, relief="flat", borderwidth=1,
                        focuscolor=C["ink"] if bg == C["accent"] else C["accent"],
                        anchor="w" if name == "Section.TButton" else "center",
                        width=0, font=font(root, size, "bold"), padding=tuple(map(p, pad)))
        style.map(name, foreground=[("disabled", "#889cb0"), ("!disabled", fg)],
                  bordercolor=[("disabled", C["border"]), ("focus", C["accent"]), ("active", hover)],
                  background=[("disabled", C["panel_soft"]), ("pressed", hover), ("active", hover)],
                  lightcolor=[("disabled", C["panel_soft"]), ("active", hover)],
                  darkcolor=[("disabled", C["panel_soft"]), ("active", hover)],
                  relief=[("pressed", "flat")])
    for kind in ("TEntry", "TCombobox"):
        style.configure(kind, padding=(p(9), p(7)), insertcolor=C["text"], fieldbackground=C["input"],
                        bordercolor=C["border_soft"], lightcolor=C["input"], darkcolor=C["input"],
                        selectbackground=C["accent_dim"], selectforeground=C["accent_soft"],
                        arrowcolor=C["text_secondary"], arrowsize=p(14), background=C["panel_soft"])
        style.map(kind, fieldbackground=[("readonly", C["input"]), ("disabled", C["panel"])],
                  foreground=[("disabled", C["muted"]), ("readonly", C["text"])],
                  selectbackground=[("readonly", C["input"])], selectforeground=[("readonly", C["text"])],
                  bordercolor=[("focus", C["accent"]), ("active", "#577897")],
                  lightcolor=[("focus", C["input"])], darkcolor=[("focus", C["input"])])
    style.configure("TCheckbutton", font=font(root, 14), padding=(0, p(4)), indicatorbackground=C["input"],
                    indicatormargin=(1, 1, p(8), 1), indicatorforeground=C["accent"], indicatorsize=p(15))
    style.map("TCheckbutton", background=[("active", C["panel"])],
              indicatorbackground=[("selected", C["accent"]), ("active", C["panel_soft"])],
              indicatorforeground=[("selected", C["ink"])])
    style.configure("Treeview", rowheight=p(34), fieldbackground=C["panel"], background=C["panel"],
                    foreground=C["text_secondary"], borderwidth=0, font=font(root, 13))
    style.map("Treeview", background=[("selected", "#1d4352")], foreground=[("selected", C["text"])])
    style.configure("Treeview.Heading", font=font(root, 13, "bold"), padding=(p(5), p(7)),
                    background=C["panel_soft"], foreground=C["text_secondary"], relief="flat")
    style.map("Treeview.Heading", background=[("active", C["border_soft"])])
    for axis in ("Vertical", "Horizontal"):
        key = axis + ".TScrollbar"
        style.layout(key, [(axis + ".Scrollbar.trough", {"sticky": "nswe", "children": [
            (axis + ".Scrollbar.thumb", {"expand": "1", "sticky": "nswe"})]})])
        style.configure(key, width=p(10), arrowsize=p(10), gripcount=0, relief="flat",
                        borderwidth=0, background=C["border_soft"], troughcolor=C["panel"],
                        lightcolor=C["border_soft"], darkcolor=C["border_soft"])
        style.map(key, background=[("active", "#65829e")])
    style.configure("Horizontal.TProgressbar", background=C["accent"], borderwidth=0,
                    lightcolor=C["accent"], darkcolor=C["accent"], thickness=p(4))


def frame(parent, bg=None, **kw):
    return tk.Frame(parent, bg=bg or parent["bg"], **kw)


def label(parent, text="", *, size=14, color=None, bold=False, wrap=False, **kw):
    """Wrap to the space actually provided, independent of absolute path length."""
    opts = dict(anchor="w", justify="left", bg=parent["bg"], fg=color or C["text"],
                padx=0, pady=0, bd=0, font=font(parent, size, "bold" if bold else "normal"))
    opts.update(kw)
    if isinstance(text, tk.Variable):
        opts["textvariable"] = text
    else:
        opts["text"] = text
    if wrap:
        opts.update(wraplength=dp(parent, 260))
    item = tk.Label(parent, **opts)
    if wrap:
        def resize(event):
            width = max(30, event.width - int(item["padx"]) * 2 - 2)
            if int(item["wraplength"]) != width:
                item.configure(wraplength=width)
        item.bind("<Configure>", resize)
    return item


def button(parent, text, action, style="TButton", **kw):
    return ttk.Button(parent, text=text, command=action, cursor="hand2", style=style, **kw)


def rule(parent):
    frame(parent, C["border"], height=1).pack(fill="x")


def card(parent, pad=20, gap=14):
    shell = frame(parent, C["panel"], highlightthickness=1, highlightbackground=C["border"])
    shell.pack(fill="x", pady=(0, dp(parent, gap)))
    inner = frame(shell)
    inner.pack(fill="x", padx=dp(parent, pad), pady=dp(parent, pad))
    return inner


class ScrollPane(tk.Frame):
    """An independently scrolling column with a single, full-width content frame."""
    def __init__(self, parent, bg, pad=0):
        super().__init__(parent, bg=bg)
        self.px = dp(self, pad)
        self.surface = tk.Canvas(self, bg=bg, bd=0, highlightthickness=0, width=1, height=1,
                                 yscrollincrement=1, takefocus=0)
        self.bar = ttk.Scrollbar(self, orient="vertical", command=self.surface.yview)
        self.surface.configure(yscrollcommand=self._scrollbar)
        self.surface.pack(side="left", fill="both", expand=True)
        self.body = frame(self.surface, bg)
        self.window = self.surface.create_window((self.px, self.px), window=self.body, anchor="nw")
        self.surface.bind("<Configure>", self._resize)
        self.body.bind("<Configure>", self._region)

    def _resize(self, event):
        self.surface.itemconfigure(self.window, width=max(1, event.width - 2 * self.px))

    def _region(self, event):
        self.surface.configure(scrollregion=(0, 0, event.width + 2 * self.px, event.height + 2 * self.px))

    def _scrollbar(self, first, last):
        if float(first) <= 0 and float(last) >= 1:
            self.bar.pack_forget()
        elif not self.bar.winfo_manager():
            self.bar.pack(side="right", fill="y", before=self.surface)
        self.bar.set(first, last)

    def top(self):
        self.surface.yview_moveto(0)

    def reveal(self, widget, margin=8):
        canvas = self.surface
        top = widget.winfo_rooty() - canvas.winfo_rooty()
        bottom = top + widget.winfo_height() - canvas.winfo_height()
        offset = min(top - margin, 0) if top < margin else max(bottom + margin, 0)
        if offset:
            canvas.yview_scroll(int(offset), "units")


class Fold(tk.Frame):
    """A keyboard accessible, inline disclosure. Does not create a nested scroll area."""
    def __init__(self, parent, title, opened=False):
        super().__init__(parent, bg=parent["bg"])
        rule(self)
        self.title = title
        self.toggle = button(self, "", lambda: self.set_open(not self.open), "Section.TButton")
        self.toggle.pack(fill="x", pady=dp(self, 3))
        self.body = frame(self)
        self.set_open(opened)

    def set_open(self, opened):
        self.open = bool(opened)
        self.toggle.configure(text=("−   " if self.open else "＋   ") + self.title)
        if self.open:
            self.body.pack(fill="x", pady=(0, dp(self, 13)))
        else:
            self.body.pack_forget()


class FilePicker(tk.Frame):
    """Show the file name in full. Keep the raw path editable only on explicit request."""
    def __init__(self, parent, title, var, choose, load, placeholder):
        super().__init__(parent, bg=parent["bg"])
        self.placeholder = placeholder
        self.select = choose
        self.var = var
        p = lambda n: dp(self, n)
        row = frame(self)
        row.pack(fill="x", pady=(0, p(5)))
        self.heading = label(row, title, bold=True)
        self.heading.pack(side="left")
        self.path_button = button(row, "パス入力", self.edit, "Link.TButton")
        self.path_button.pack(side="right")
        self.field = frame(self, C["input"], highlightbackground=C["border_soft"], highlightthickness=1)
        self.field.pack(fill="x")
        self.browse = button(self.field, "選択", choose, "Small.TButton")
        self.browse.pack(side="right", padx=p(5), pady=p(5))
        self.name = label(self.field, placeholder, size=13, wrap=True, color=C["muted"], cursor="hand2")
        self.name.pack(fill="x", expand=True, side="left", padx=(p(11), p(6)), pady=p(7))
        self.name.bind("<Button-1>", lambda _: self.browse.invoke())
        self.editor = frame(self)
        self.load = button(self.editor, "読込", load, "Small.TButton")
        self.load.pack(side="right", padx=(p(7), 0))
        self.entry = ttk.Entry(self.editor, width=1, textvariable=var)
        self.entry.pack(fill="x", side="left", expand=True)
        self.entry.bind("<Return>", lambda _: self.load.invoke())
        self.entry.bind("<Escape>", lambda _: self.close())
        self._path = ""

    def edit(self):
        if self.editor.winfo_manager():
            self.close()
            return
        self.editor.pack(fill="x", pady=(dp(self, 6), 0))
        self.path_button.configure(text="閉じる")
        self.entry.focus_set()
        self.entry.xview_moveto(1)
        self.entry.selection_range(0, "end")

    def close(self):
        self.editor.pack_forget()
        self.path_button.configure(text="パス入力")
        if self.var.get() != self._path:
            self.var.set(self._path)

    def display(self, path=None, *, alias=""):
        self._path = str(path) if path else ""
        self.close()
        self.name.configure(text=alias or (path.name if path else self.placeholder),
                            fg=C["text"] if path or alias else C["muted"])
        self.browse.configure(text="変更" if path or alias else "選択")


def add_navigation(parent, tabs, action, *, main=False):
    """A row of real ttk buttons with a shared selected state and focus order."""
    buttons = {}
    for key, title in tabs:
        slot = frame(parent)
        slot.pack(side="left", fill="y", padx=(0, dp(parent, 4)))
        btn = button(slot, title, lambda k=key: action(k), "Tab.TButton" if main else "Segment.TButton")
        line = frame(slot, height=dp(parent, 3) if main else 1)
        if main:
            line.pack(side="bottom", fill="x", padx=dp(parent, 8))
        btn.pack(fill="both", expand=True)
        buttons[key] = (btn, line)

    def select(current):
        for key, (btn, line) in buttons.items():
            on = key == current
            if main:
                btn.configure(style="Current.TButton" if on else "Tab.TButton")
                line.configure(bg=C["accent"] if on else C["panel"])
            else:
                btn.configure(style="Selected.TButton" if on else "Segment.TButton")
    return select


def table(parent, columns, rows):
    parent.grid_columnconfigure(0, weight=1)
    parent.grid_rowconfigure(0, weight=1)
    tree = ttk.Treeview(parent, columns=[name for name, *_ in columns], height=rows,
                        show="headings", selectmode="browse")
    for key, title, width, anchor in columns:
        tree.heading(key, text=title, anchor=anchor)
        tree.column(key, width=dp(tree, width), minwidth=dp(tree, width), anchor=anchor)
    tree.grid(row=0, column=0, sticky="nsew")
    ybar = ttk.Scrollbar(parent, orient="vertical", command=tree.yview)
    xbar = ttk.Scrollbar(parent, orient="horizontal", command=tree.xview)
    ybar.grid(row=0, column=1, sticky="ns")
    xbar.grid(row=1, column=0, sticky="ew")
    def sync(bar, a, b):
        bar.set(a, b)
        if float(a) <= 0 and float(b) >= 1:
            bar.grid_remove()
        else:
            bar.grid()
    tree.configure(xscrollcommand=lambda a, b: sync(xbar, a, b), yscrollcommand=lambda a, b: sync(ybar, a, b))
    tree.tag_configure("stripe", background=C["panel_alt"])
    return tree


def brand(parent):
    """A small moon and candlesticks mark drawn at the device scale."""
    p = lambda n: dp(parent, n)
    logo = tk.Canvas(parent, bg=C["panel"], width=p(40), height=p(40), bd=0, highlightthickness=0)
    logo.create_oval(p(2), p(3), p(36), p(37), fill=C["accent"], outline="")
    logo.create_oval(p(9), p(-1), p(39), p(30), fill=C["panel"], outline="")
    for x, y, height, color in ((17, 17, 7, C["accent"]), (24, 12, 9, C["accent_soft"]), (31, 8, 6, C["price"])):
        logo.create_line(p(x), p(y-3), p(x), p(y+height+3), fill=color, width=p(1))
        logo.create_rectangle(p(x-2), p(y), p(x+2), p(y+height), fill=color, outline="")
    return logo

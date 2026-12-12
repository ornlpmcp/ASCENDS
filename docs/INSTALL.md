# Install and start ASCENDS

This guide is for first-time users on Windows or macOS. You do not need Python
or any other software. Nothing is installed on your computer, and ASCENDS works
without an internet connection. Your data never leaves your machine.

## 1. Download

Download the zip file for your computer from the Releases page:

| Your computer | File name ends with |
|---|---|
| Windows 10 or 11 | `windows-amd64.zip` |
| Mac with Apple chip (M1 or later) | `macOS-arm64.zip` |
| Older Mac with Intel chip | `macOS-x86_64.zip` (if offered) |

Not sure which Mac you have? Apple menu → About This Mac. "Chip: Apple M…" means Apple chip.

## 2. Unzip

- **Windows:** right-click the zip → **Extract All…** → **Extract**. Do not run
  ASCENDS from inside the zip window: Windows shows the files, but they cannot
  run from there.
- **macOS:** double-click the zip. A folder appears next to it.

Move the folder anywhere you like, for example Documents.

## 3. Start

Open the folder. It contains two items:

- **Start ASCENDS**: double-click this.
- **START HERE.txt**: a short version of this guide.

A text window opens (black on Windows, Terminal on macOS), and then your
browser shows ASCENDS at `http://127.0.0.1:7777`. Keep the text window open
while you work. The first start can take up to a minute; later starts are
faster.

### The first time on Windows

Windows may show **"Windows protected your PC"** because ASCENDS is not yet
signed with a code-signing certificate.

1. Click **More info**.
2. Click **Run anyway**.

You only do this once per download.

### The first time on macOS

macOS may say **"Start ASCENDS" cannot be opened because Apple cannot check it
for malicious software**, or that it is from an unidentified developer.

1. Click **Done** (or **Cancel**).
2. Right-click (or Control-click) **Start ASCENDS** and choose **Open**.
3. Click **Open** in the dialog.

If there is no Open button: Apple menu → **System Settings** → **Privacy &
Security**, scroll down to the message about "Start ASCENDS", and click
**Open Anyway**.

You only do this once per download.

## 4. Stop

Close the text window. The browser tab stops working until you start ASCENDS again.

## Where your work is saved

- Saved runs (trained models, reports, predictions): `app/ASCENDS/runs` inside
  the ASCENDS folder.
- To move to a newer version, copy the `runs` folder into the new version's
  `app/ASCENDS` folder.

## Problems

| What you see | What to do |
|---|---|
| The browser does not open | Open a browser yourself and go to `http://127.0.0.1:7777`. |
| "Address already in use" or port 7777 busy | ASCENDS is probably already running in another window. Use that one, or close it and start again. |
| The page says it cannot connect | The text window was closed. Start ASCENDS again. |
| Korean or accented column names look garbled | Save the file from Excel as **CSV UTF-8**, or as plain CSV: ASCENDS reads both, including Korean Excel files. If it still looks wrong, tell us which program saved it. |
| macOS: "permission denied" | The zip was unpacked by a tool that dropped permissions. Unzip with Finder (double-click). |
| Windows: nothing happens | Make sure you extracted the zip (step 2) and are not running from inside it. |

## For developers

To run from source instead, see [README.dev.md](README.dev.md).

/***************************************************************************
 *
 * Author: "Sjors H.W. Scheres"
 * MRC Laboratory of Molecular Biology
 *
 * This program is free software; you can redistribute it and/or modify
 * it under the terms of the GNU General Public License as published by
 * the Free Software Foundation; either version 2 of the License, or
 * (at your option) any later version.
 *
 * This program is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 * GNU General Public License for more details.
 *
 * This complete copyright notice must be included in any revised version of the
 * source code. Additional authorship citations may be added, but existing
 * author citations must be preserved.
 ***************************************************************************/


#include "src/gui_mainwindow.h"
#include "src/local_cache.h"

#define STR_HELPER(x) #x
#define STR(x) STR_HELPER(x)
bool show_expand_stdout;

// The StdOutDisplay allows looking at the entire stdout or stderr file
int StdOutDisplay::handle(int ev)
{
	if (ev == FL_PUSH && Fl::event_clicks())
	{
		if (current_job < 0 || current_job >= (int)pipeline.processList.size())
			return 0;
		current_browse_directory = pipeline.processList[current_job].name;
		FileName fn = current_browse_directory + fn_file;
		if (exists(fn))
		{
			int w = relion_neon::scaled(860);
			int h = relion_neon::scaled(480);
			relion_neon::clampWindowToWorkArea(w, h);
			if (fn_file == "run.out" || fn_file == "run.err")
			{
				// Strip '\r' and ANSI CSI escapes in memory (zero shell spawns, zero .gui_tmpstd on NAS)
				NoteEditorWindow* win = new NoteEditorWindow(w, h, fn.c_str(), fn.c_str(), false, true);
				win->show();
				return 1;
			}
			else
			{
				NoteEditorWindow* win = new NoteEditorWindow(w, h, fn.c_str(), fn, !maingui_do_read_only, false);
				win->show();
				return 1;
			}
		}
	}

	return Fl_Text_Display::handle(ev);
}

int SchedulerWindow::fill(FileName _pipeline_name, std::vector<FileName> _scheduled_jobs)
{
	this->color(GUI_BACKGROUND_COLOR);
	this->begin();

	const int font_sz = relion_neon::scaledFont(ENTRY_FONTSIZE);
	const int ystep = relion_neon::scaled(32);
	const int btn_bar_h = relion_neon::scaled(44);
	int current_y = 8, max_y = 8;
	int xcol = w() - relion_neon::scaled(130);

	// Heap-allocated Fl_Scroll owned by SchedulerWindow (fixes stack-object UAF)
	scroll = new Fl_Scroll(0, 0, w(), h() - btn_bar_h);
	scroll->type(Fl_Scroll::VERTICAL);
	scroll->color(GUI_BACKGROUND_COLOR);
	scroll->begin();

	my_jobs.clear();
	check_buttons.clear();
	pipeline_name = _pipeline_name;
	for (size_t ijob = 0; ijob < _scheduled_jobs.size(); ijob++)
	{
		my_jobs.push_back(_scheduled_jobs[ijob]);
		int xcoor = (ijob < 1 + _scheduled_jobs.size() / 2) ? 20 : w() / 2;
		if (ijob == 1 + _scheduled_jobs.size() / 2)
			current_y = 8;
		Fl_Check_Button *mycheck = new Fl_Check_Button(xcoor, current_y, w() / 2 - 36, ystep - 8, NULL);
		mycheck->copy_label(_scheduled_jobs[ijob].c_str());
		mycheck->labelsize(font_sz);
		mycheck->labelcolor(NEON_FG_TEXT);
		mycheck->selection_color(NEON_CYAN);
		check_buttons.push_back(mycheck);
		mycheck->value(1);
		current_y += ystep;
		if (current_y > max_y)
			max_y = current_y;
	}

	current_y = max_y + 6;
	const int in_w = relion_neon::scaled(105);
	schedule_name = new Fl_Input(xcol, current_y, in_w, ystep - 8, "Provide a name for this schedule: ");
	current_y += ystep;
	wait_before = new Fl_Input(xcol, current_y, in_w, ystep - 8, "Wait this many minutes before starting?");
	current_y += ystep;
	repeat = new Fl_Input(xcol, current_y, in_w, ystep - 8, "Run the jobs how many times?");
	current_y += ystep;
	wait = new Fl_Input(xcol, current_y, in_w, ystep - 8, "Wait at least in between (in minutes)?");
	current_y += ystep;
	wait_after = new Fl_Input(xcol, current_y, in_w, ystep - 8, "Wait at least after each job (in seconds)?");

	Fl_Input *inps[5] = {schedule_name, wait_before, repeat, wait, wait_after};
	const char *defs[5] = {"schedule1", "0", "1", "15", "10"};
	for (int k = 0; k < 5; k++)
	{
		inps[k]->value(defs[k]);
		inps[k]->color(GUI_INPUT_COLOR);
		inps[k]->textcolor(NEON_FG_TEXT);
		inps[k]->labelcolor(NEON_FG_TEXT);
		inps[k]->textsize(font_sz);
		inps[k]->labelsize(font_sz);
	}
	scroll->end();

	const int btn_w = relion_neon::scaled(90);
	const int btn_h = relion_neon::scaled(30);
	const int btn_y = h() - btn_bar_h + (btn_bar_h - btn_h) / 2;

	Fl_Button *execute_button = new Fl_Button(w() - 2 * btn_w - 24, btn_y, btn_w, btn_h, "Execute");
	execute_button->color(GUI_RUNBUTTON_COLOR);
	execute_button->labelcolor(NEON_FG_TEXT);
	execute_button->labelsize(font_sz);
	execute_button->callback(cb_execute, this);

	Fl_Button *cancel_button = new Fl_Button(w() - btn_w - 12, btn_y, btn_w, btn_h, "Cancel");
	cancel_button->color(GUI_BUTTON_DARK_COLOR);
	cancel_button->labelcolor(NEON_FG_TEXT);
	cancel_button->labelsize(font_sz);
	cancel_button->callback(cb_cancel, this);

	this->end();
	this->resizable(scroll);
	this->size_range(relion_neon::scaled(420), relion_neon::scaled(280));
	this->callback(cb_cancel, this);
	this->show();
	return 0;
}

void SchedulerWindow::cb_cancel(Fl_Widget*, void* v)
{
	SchedulerWindow* T = (SchedulerWindow*)v;
	T->hide();
	Fl::delete_widget(T);
}

void SchedulerWindow::cb_execute(Fl_Widget*, void* v)
{
	SchedulerWindow* T = (SchedulerWindow*)v;
	T->cb_execute_i();
	T->hide();
	Fl::delete_widget(T);
}

void SchedulerWindow::cb_execute_i()
{
	FileName fn_sched(schedule_name->value());
	FileName fn_check = "RUNNING_PIPELINER_" + pipeline_name + "_" + fn_sched;
	if (exists(fn_check))
	{
		std::string msg =  "ERROR: a file called " + fn_check + " already exists. \n This implies another set of scheduled jobs with this name is already running. \n Cancelling job execution...";
		fl_message("%s", msg.c_str());
	}
	else
	{
		std::string myrepeat(repeat->value());
		std::string mywait(wait->value());
		std::string mywait_before(wait_before->value());
		std::string mywait_after(wait_after->value());

		if (use_ccpem_pipeliner)
		{
			std::string command = "reSPYon --run_schedule ";
			command += " --name " + fn_sched;
			command += " --nr_repeats " + myrepeat;
			command += " --min_between " + mywait;
			command += " --wait_min_before " + mywait_before;
			command += " --wait_sec_after " + mywait_after;
			command += " --jobs ";

			for (int ijob = 0; ijob < my_jobs.size(); ijob++)
			{
				if (check_buttons[ijob]->value())
					command += my_jobs[ijob] + " ";
			}

			// Run this in the background, so control returns to the window
			command += " &";
			int res = system(command.c_str());
			std::string message = "Running schedule " +  fn_sched + " with " + myrepeat + " repeats";
			std::cout << message << std::endl;
			std::cout << " Stop execution of this set of scheduled jobs with the command: CL_pipeline --stop_schedule " << fn_sched << std::endl;
		}
		else
		{
			// Make a string with all job-ids to process
			std::string jobids="\"";
			for (int ijob = 0; ijob < my_jobs.size(); ijob++)
			{
				if (check_buttons[ijob]->value())
					jobids += my_jobs[ijob] + " ";
			}
			jobids += "\"";

			std::string command = "relion_pipeliner --pipeline " + pipeline_name;
			command += " --schedule " + fn_sched;
			command += " --repeat " + myrepeat;
			command += " --min_wait " + mywait;
			command += " --min_wait_before " + mywait_before;
			command += " --sec_wait_after " + mywait_after;
			command += " --RunJobs " + jobids;
			// Run this in the background, so control returns to the window
			command += " &";
			int res = system(command.c_str());
			std::cout << " Launching: " << command << std::endl;
			std::cout << " Stop execution of this set of scheduled jobs by deleting file: " << fn_check << std::endl;
		}
	}
}

NoteEditorWindow::NoteEditorWindow(int w, int h, const char* title, FileName _fn_note, bool _allow_save, bool _strip_cr)
	: Fl_Double_Window(w, h, NULL), editor(NULL), textbuff_note(NULL), allow_save(_allow_save)
{
	if (title != NULL)
		this->copy_label(title);
	this->color(GUI_BACKGROUND_COLOR);
	const int btn_bar_h = relion_neon::scaled(46);
	const int font_sz = relion_neon::scaledFont(13);

	editor = new Fl_Text_Editor(8, 8, w - 16, h - btn_bar_h - 12);
	editor->color(NEON_BG_DEEP);
	editor->textcolor(NEON_FG_TEXT);
	editor->cursor_color(NEON_CYAN);
	editor->textfont(_strip_cr ? FL_COURIER : FL_HELVETICA);
	editor->textsize(font_sz);
	editor->wrap_mode(Fl_Text_Display::WRAP_AT_BOUNDS, 0);
	textbuff_note = new Fl_Text_Buffer;
	editor->buffer(textbuff_note);
	textbuff_note->transcoding_warning_action = NULL;
	fn_note = _fn_note;
	if (exists(fn_note))
	{
		if (_strip_cr)
		{
			std::ifstream in(fn_note.c_str(), std::ios::in | std::ios::binary);
			if (in.good())
			{
				std::ostringstream ss;
				ss << in.rdbuf();
				std::string cleaned = relion_neon::stripCarriageReturnsText(ss.str());
				textbuff_note->text(cleaned.c_str());
			}
		}
		else
		{
			int err = textbuff_note->loadfile(fn_note.c_str());
			(void)err;
		}
	}
	else
	{
		textbuff_note->text("Describe what this job or project is about here...");
	}
	editor->insert_position(editor->buffer()->length());
	editor->show_insert_position();

	const int btn_w = relion_neon::scaled(90);
	const int btn_h = relion_neon::scaled(30);
	const int btn_y = h - btn_bar_h + (btn_bar_h - btn_h) / 2;

	if (allow_save)
	{
		Fl_Button *save_button = new Fl_Button(w - 2 * btn_w - 20, btn_y, btn_w, btn_h, "Save");
		save_button->color(GUI_RUNBUTTON_COLOR);
		save_button->labelcolor(NEON_FG_TEXT);
		save_button->labelsize(font_sz);
		save_button->callback(cb_save, this);
	}

	Fl_Button *cancel_button = new Fl_Button(w - btn_w - 10, btn_y, btn_w, btn_h, allow_save ? "Cancel" : "Close");
	cancel_button->color(GUI_BUTTON_DARK_COLOR);
	cancel_button->labelcolor(NEON_FG_TEXT);
	cancel_button->labelsize(font_sz);
	cancel_button->callback(cb_cancel, this);

	this->end();
	this->resizable(editor);
	this->size_range(relion_neon::scaled(400), relion_neon::scaled(240));
	this->callback(cb_cancel, this);
}

NoteEditorWindow::~NoteEditorWindow()
{
	if (editor != NULL)
		editor->buffer(NULL);
	delete textbuff_note;
	textbuff_note = NULL;
}

void NoteEditorWindow::cb_cancel(Fl_Widget*, void* v)
{
	NoteEditorWindow* T = (NoteEditorWindow*)v;
	T->hide();
	Fl::delete_widget(T);
}

void NoteEditorWindow::cb_save(Fl_Widget*, void* v)
{
	NoteEditorWindow* T = (NoteEditorWindow*)v;
	T->cb_save_i();
	T->hide();
	Fl::delete_widget(T);
}

void NoteEditorWindow::cb_save_i()
{
	int err = textbuff_note->savefile(fn_note.c_str());
}

GuiMainWindow::GuiMainWindow(int w, int h, const char* title, FileName fn_pipe,
		int _update_every_sec, int _exit_after_sec, bool _do_read_only, bool _do_tomo,
		bool _use_ccpem_pipeliner, bool _do_projdir)
	: Fl_Double_Window(w, h, title),
	  menubar(NULL), menubar2(NULL), stdoutbox(NULL), stderrbox(NULL),
	  ui_scale(relion_neon::getUiScale()), splitter_ratio(0.56),
	  is_showing_initial_screen(true), welcome_box(NULL), log_splitter(NULL),
	  hdr_finished(NULL), hdr_running(NULL), hdr_scheduled(NULL),
	  hdr_input(NULL), hdr_output(NULL), finished_filter_input(NULL)
{
	const int win_w = w;
	const int win_h = h;

	// Clean window-manager close without letting Escape accidentally close the GUI
	this->callback(cb_window_close, this);

	// Set initial Timer
	tickTimeLastChanged();

	show_expand_stdout = false;

	// Setup read_only
	maingui_do_read_only = _do_read_only;
	pipeline.do_read_only = _do_read_only;
	do_order_alphabetically = false;
	use_ccpem_pipeliner = _use_ccpem_pipeliner;

	FileName fn_lock=".gui_projectdir";
	if (!exists(fn_lock))
	{
		if (_do_projdir)
		{
			touch(fn_lock);
		}
		else
		{
			int ret = fl_choice("Your current directory does not look like a RELION project directory.\nOnly run the RELION GUI from your project directory.\nDo you want to start a new project here?", "No", "Yes", 0);
			this->begin(); // apparently fl_choice changes Fl_Group::current. Thus, we have to reclaim it.
			if (ret == 1)
			{
				touch(fn_lock);
				// make the runfile temp dir for the ccpem pipeliner
				std::string dircom = "mkdir -p .TMP_runfiles";
				int res = system(dircom.c_str());
				(void)res;
			}
			else
			{
				std::cout << " Exiting ... " << std::endl;
				exit(0);
			}
		}
	}

	// First setup the old part of the GUI
	h = GUIHEIGHT_OLD;

	// Pure vector-drawn RELION-5 Neon welcome screen (zero XPM pixel upload over ssh -X)
	background_grp = new Fl_Group(WCOL0, 2, GUIWIDTH - WCOL0 - 4, h - 96);
	background_grp->begin();
	welcome_box = new relion_neon::NeonWelcomeBox(WCOL0 + 4, 4, GUIWIDTH - WCOL0 - 12, h - 100);
	image_box = NULL;
	xpm_image = NULL;
	background_grp->resizable(welcome_box);
	background_grp->end();

	// Read in the pipeline STAR file if it exists
	pipeline.name = fn_pipe;
	if (exists(pipeline.name + "_pipeline.star"))
	{
		std::string lock_message = "mainGUI constructor";
		pipeline.read(DO_LOCK, lock_message);
		// With the locking system, each read needs to be followed soon with a write
		pipeline.write(DO_LOCK);
	}
	else
	{
		pipeline.write();
	}

	if (use_ccpem_pipeliner)
		color(NEON_CCPEM_BG);
	else
		color(GUI_BACKGROUND_COLOR);

	menubar = new Fl_Menu_Bar(0, 0, WCOL0 - 4, MENUHEIGHT);
	menubar->color(NEON_BG_PANEL);
	menubar->textcolor(NEON_FG_TEXT);
	menubar->selection_color(FL_SELECTION_COLOR);
	menubar->add("File/Re-read pipeline",  FL_ALT+'r', cb_reread_pipeline, this);
	menubar->add("File/Edit project note",  FL_ALT+'e', cb_edit_project_note, this);
	if (!maingui_do_read_only)
		menubar->add("File/Print all notes",  0, cb_print_notes, this);
	if (!maingui_do_read_only)
		menubar->add("File/Remake .Nodes\\/",  FL_ALT+'n', cb_remake_nodesdir, this);
	menubar->add("File/Display",  FL_ALT+'d', cb_display, this);
	menubar->add("File/_Show initial screen",  FL_ALT+'z', cb_show_initial_screen, this);
	if (!maingui_do_read_only)
		menubar->add("File/_Empty trash",  FL_ALT+'t', cb_empty_trash, this);
	menubar->add("File/About", 0, cb_about, this);
	menubar->add("File/Quit", FL_ALT+'q', cb_quit, this);
	if (!maingui_do_read_only)
	{
		menubar->add("Jobs/Save job.star",  FL_ALT+'s', cb_save, this);
		menubar->add("Jobs/_Load job.star",  FL_ALT+'l', cb_load, this);
	}
	menubar->add("Jobs/Order alphabetically",  FL_ALT+'a', cb_order_jobs_alphabetically, this);
	menubar->add("Jobs/_Order chronologically",  FL_ALT+'c', cb_order_jobs_chronologically, this);
	if (!maingui_do_read_only)
	{
		menubar->add("Jobs/Undelete job(s)",  FL_ALT+'u', cb_undelete_job, this);
		menubar->add("Jobs/_Toggle overwrite button", FL_ALT+'o', cb_toggle_overwrite_continue, this);
		menubar->add("Jobs/Run scheduled jobs", 0, cb_start_pipeliner, this);
		menubar->add("Jobs/_Stop running scheduled jobs", 0, cb_stop_pipeliner, this);
		menubar->add("Jobs/Gently clean all jobs",  FL_ALT+'g', cb_gently_clean_all_jobs, this);
		menubar->add("Jobs/Harshly clean all jobs",  FL_ALT+'h', cb_harshly_clean_all_jobs, this);
	}

	// Load persisted workstation local NVMe cache path if unset in environment
	relion_neon::loadPersistedLocalCacheSettings();
	relion_cache::reloadConfig();

	// Non-intrusive NFS/SMB slow-storage advisor (stdout info only, never blocks X11/automation)
	if (relion_cache::isRemotePath(".", /*ignore_force=*/true))
	{
		const bool cache_ready = !relion_cache::getCacheDir().empty();
		const char *sdir = getenv("RELION_SCRATCH_DIR");
		if (!cache_ready && (sdir == NULL || sdir[0] == '\0'))
		{
			std::cout << " [RELION-5 Neon Storage Advisor] Project directory resides on remote storage ("
			          << relion_cache::describePathFilesystem(".")
			          << ") with no active local NVMe cache configured.\n"
			          << "   Tip: Open Neon -> Storage and Cache -> Set Local NVMe Cache Directory "
			          << "(or export RELION_LOCAL_CACHE_DIR) for automatic lazy NVMe caching across all jobs,\n"
			          << "   or configure Compute -> Copy particles to scratch directory for legacy scratch." << std::endl;
		}
	}

	// RELION-5 Neon ergonomic controls (env vars + standard other_args flags + UI scale)
	menubar->add("Neon/Storage and Cache/Set Local NVMe Cache Directory...", 0, cb_neon_set_local_cache_dir, this);
	menubar->add("Neon/Storage and Cache/Set Local Cache Limit (GiB)...", 0, cb_neon_set_local_cache_gb, this, FL_MENU_DIVIDER);
	menubar->add("Neon/Storage and Cache/Cache Mode: Auto on NFS (Default)", 0, cb_neon_set_local_cache_mode, this, FL_MENU_RADIO);
	menubar->add("Neon/Storage and Cache/Cache Mode: Off (Legacy Scratch Only)", 0, cb_neon_set_local_cache_mode, this, FL_MENU_RADIO);
	menubar->add("Neon/Storage and Cache/Cache Mode: Live Self-Check (=2)", 0, cb_neon_set_local_cache_mode, this, FL_MENU_RADIO | FL_MENU_DIVIDER);
	menubar->add("Neon/Storage and Cache/Async 3D Checkpoints (Default: On)", 0, cb_neon_toggle_async_3d_write, this, FL_MENU_TOGGLE);
	menubar->add("Neon/Storage and Cache/1-Movie Look-Ahead Prefetch (Default: On)", 0, cb_neon_toggle_movie_prefetch, this, FL_MENU_TOGGLE);
	menubar->add("Neon/Storage and Cache/Local-Staged Parallel NFS Output (Default: On)", 0, cb_neon_toggle_local_stage_out, this, FL_MENU_TOGGLE | FL_MENU_DIVIDER);
	menubar->add("Neon/Storage and Cache/Show Storage and Cache Status...", 0, cb_neon_show_storage_status, this);

	menubar->add("Neon/Blush/Persistent GPU Daemon (Default: On)", 0, cb_neon_toggle_blush_daemon, this, FL_MENU_TOGGLE);
	menubar->add("Neon/Blush/Keep Blush Temp Files (Debug)", 0, cb_neon_toggle_blush_keep_files, this, FL_MENU_TOGGLE);
	menubar->add("Neon/Blush/torch.compile (Experimental)", 0, cb_neon_toggle_blush_compile, this, FL_MENU_TOGGLE | FL_MENU_DIVIDER);
	menubar->add("Neon/Blush/Precision: FP32 Lossless (Default)", 0, cb_neon_set_blush_precision, this, FL_MENU_RADIO);
	menubar->add("Neon/Blush/Precision: Auto (Microbenchmarked)", 0, cb_neon_set_blush_precision, this, FL_MENU_RADIO);
	menubar->add("Neon/Blush/Precision: BF16 (Experimental)", 0, cb_neon_set_blush_precision, this, FL_MENU_RADIO);
	menubar->add("Neon/Blush/Precision: FP16 (Experimental)", 0, cb_neon_set_blush_precision, this, FL_MENU_RADIO | FL_MENU_DIVIDER);
	menubar->add("Neon/Blush/Set Batch Size...", 0, cb_neon_set_blush_batch, this);

	menubar->add("Neon/Current Job Flags/Set Free GPU Memory (--free_gpu_memory)...", 0, cb_neon_set_free_gpu_mem, this);
	menubar->add("Neon/Current Job Flags/Toggle Keep Scratch (--keep_scratch)", 0, cb_neon_toggle_keep_scratch, this);
	menubar->add("Neon/Current Job Flags/Toggle Reuse Scratch (--reuse_scratch)", 0, cb_neon_toggle_reuse_scratch, this, FL_MENU_DIVIDER);
	menubar->add("Neon/Current Job Flags/Toggle Blush Skip Spectral Trailing (Unsafe)...", 0, cb_neon_toggle_blush_skip_spectral, this);

	menubar->add("Neon/Version B Tools/RECOVAR Continuous Heterogeneity...", 0, cb_neon_preset_recovar, this);
	menubar->add("Neon/Version B Tools/Orientation Rebalance (orient --rebalance)...", 0, cb_neon_preset_rebalance, this);
	menubar->add("Neon/Version B Tools/Post-Hoc spIsoNet Anisotropy Restore...", 0, cb_neon_preset_posthoc_spisonet, this, FL_MENU_DIVIDER);
	menubar->add("Neon/Version B Tools/Diagnostics: 3DFSC and Orientation Audit...", 0, cb_neon_preset_diag_orient, this);
	menubar->add("Neon/Version B Tools/Diagnostics: Class3D Convergence Audit...", 0, cb_neon_preset_diag_class3d, this);
	menubar->add("Neon/Version B Tools/Diagnostics: Per-Particle Scale Audit...", 0, cb_neon_preset_diag_scale, this);
	menubar->add("Neon/Version B Tools/Diagnostics: CTF and Tilted-Ice Plane Audit...", 0, cb_neon_preset_diag_ctf, this, FL_MENU_DIVIDER);
	menubar->add("Neon/Version B Tools/CryoSPARC to STAR (pyem v0.69)...", 0, cb_neon_preset_csparc2star, this);

	menubar->add("Neon/Warp Tools/Probe Warp Environment and Models...", 0, cb_neon_warp_probe, this, FL_MENU_DIVIDER);
	menubar->add("Neon/Warp Tools/Standalone Contaminant-Masked Micrographs...", 0, cb_neon_preset_warp_mask_mics, this);
	menubar->add("Neon/Warp Tools/Import External Warp Folder for Polishing...", 0, cb_neon_preset_warp_import_polish, this);
	menubar->add("Neon/Warp Tools/Import Windows Warp 1.0.9 BoxNet2 Model...", 0, cb_neon_preset_warp_boxnet2_import, this);

	menubar->add("Neon/UI Scale/100% (Compact)", 0, cb_neon_set_scale_100, this, FL_MENU_RADIO);
	menubar->add("Neon/UI Scale/120% (Comfortable)", 0, cb_neon_set_scale_120, this, FL_MENU_RADIO);
	menubar->add("Neon/UI Scale/140% (Large, HiDPI)", 0, cb_neon_set_scale_140, this, FL_MENU_RADIO);

	menubar->add("Neon/Refresh Rate/2 seconds (Default)", 0, cb_neon_set_refresh_2, this, FL_MENU_RADIO);
	menubar->add("Neon/Refresh Rate/5 seconds (Low-bandwidth SSH)", 0, cb_neon_set_refresh_5, this, FL_MENU_RADIO);
	menubar->add("Neon/Refresh Rate/Paused (Manual refresh)", 0, cb_neon_set_refresh_pause, this, FL_MENU_RADIO);

	menubar->add("Neon/Show Active Neon Settings...", 0, cb_neon_show_settings, this);

	current_y = MENUHEIGHT + 10;

	// Fill browser in the right order
	browser = new Fl_Hold_Browser(10, MENUHEIGHT + 5, WCOL0 - 20, h - MENUHEIGHT - 60);
	browser->color(NEON_BG_DEEP);
	browser->textcolor(NEON_FG_TEXT);
	browser->textsize(RLN_FONTSIZE - 1);
	current_job = -1;

	nr_browse_tabs = 0;
	if (_do_tomo)
	{

		browse_grp[nr_browse_tabs] = new Fl_Group(WCOL0, 2, 550, 615-MENUHEIGHT);
		browser->add("Import");
		gui_jobwindows[nr_browse_tabs] = new JobWindow();
		gui_jobwindows[nr_browse_tabs]->initialise(PROC_TOMO_IMPORT);
		browse_grp[nr_browse_tabs]->end();
		nr_browse_tabs++;

		browse_grp[nr_browse_tabs] = new Fl_Group(WCOL0, 2, 550, 615-MENUHEIGHT);
		browser->add("Motion correction");
		gui_jobwindows[nr_browse_tabs] = new JobWindow();
		gui_jobwindows[nr_browse_tabs]->initialise(PROC_MOTIONCORR, _do_tomo);
		browse_grp[nr_browse_tabs]->end();
		nr_browse_tabs++;

		browse_grp[nr_browse_tabs] = new Fl_Group(WCOL0, 2, 550, 615-MENUHEIGHT);
		browser->add("CTF estimation");
		gui_jobwindows[nr_browse_tabs] = new JobWindow();
		gui_jobwindows[nr_browse_tabs]->initialise(PROC_CTFFIND, _do_tomo);
		browse_grp[nr_browse_tabs]->end();
		nr_browse_tabs++;

        browse_grp[nr_browse_tabs] = new Fl_Group(WCOL0, 2, 550, 615-MENUHEIGHT);
        browser->add("Align tilt-series");
        gui_jobwindows[nr_browse_tabs] = new JobWindow();
        gui_jobwindows[nr_browse_tabs]->initialise(PROC_TOMO_ALIGN_TILTSERIES);
        browse_grp[nr_browse_tabs]->end();
        nr_browse_tabs++;

        browse_grp[nr_browse_tabs] = new Fl_Group(WCOL0, 2, 550, 615-MENUHEIGHT);
        browser->add("Select tilt-series");
        gui_jobwindows[nr_browse_tabs] = new JobWindow();
        gui_jobwindows[nr_browse_tabs]->initialise(PROC_TOMO_SELECT_TILTSERIES);
        browse_grp[nr_browse_tabs]->end();
        nr_browse_tabs++;

        browse_grp[nr_browse_tabs] = new Fl_Group(WCOL0, 2, 550, 615-MENUHEIGHT);
        browser->add("Reconstruct tomograms");
        gui_jobwindows[nr_browse_tabs] = new JobWindow();
        gui_jobwindows[nr_browse_tabs]->initialise(PROC_TOMO_RECONSTRUCT_TOMOGRAM);
        browse_grp[nr_browse_tabs]->end();
        nr_browse_tabs++;

        browse_grp[nr_browse_tabs] = new Fl_Group(WCOL0, 2, 550, 615-MENUHEIGHT);
        browser->add("Denoise tomograms");
        gui_jobwindows[nr_browse_tabs] = new JobWindow();
        gui_jobwindows[nr_browse_tabs]->initialise(PROC_TOMO_DENOISE_TOMOGRAM);
        browse_grp[nr_browse_tabs]->end();
        nr_browse_tabs++;

        browse_grp[nr_browse_tabs] = new Fl_Group(WCOL0, 2, 550, 615-MENUHEIGHT);
        browser->add("Pick tomograms");
        gui_jobwindows[nr_browse_tabs] = new JobWindow();
        gui_jobwindows[nr_browse_tabs]->initialise(PROC_TOMO_PICK_TOMOGRAM);
        browse_grp[nr_browse_tabs]->end();
        nr_browse_tabs++;

        browse_grp[nr_browse_tabs] = new Fl_Group(WCOL0, 2, 550, 615-MENUHEIGHT);
		browser->add("Extract subtomos");
		gui_jobwindows[nr_browse_tabs] = new JobWindow();
		gui_jobwindows[nr_browse_tabs]->initialise(PROC_TOMO_SUBTOMO);
		browse_grp[nr_browse_tabs]->end();
		nr_browse_tabs++;
	}
	else
	{

		browse_grp[nr_browse_tabs] = new Fl_Group(WCOL0, 2, 550, 615-MENUHEIGHT);
		browser->add("Import");
		gui_jobwindows[nr_browse_tabs] = new JobWindow();
		gui_jobwindows[nr_browse_tabs]->initialise(PROC_IMPORT);
		browse_grp[nr_browse_tabs]->end();
		nr_browse_tabs++;

		browse_grp[nr_browse_tabs] = new Fl_Group(WCOL0, 2, 550, 615-MENUHEIGHT);
		browser->add("Motion correction");
		gui_jobwindows[nr_browse_tabs] = new JobWindow();
		gui_jobwindows[nr_browse_tabs]->initialise(PROC_MOTIONCORR);
		browse_grp[nr_browse_tabs]->end();
		nr_browse_tabs++;

		browse_grp[nr_browse_tabs] = new Fl_Group(WCOL0, 2, 550, 615-MENUHEIGHT);
		browser->add("CTF estimation");
		gui_jobwindows[nr_browse_tabs] = new JobWindow();
		gui_jobwindows[nr_browse_tabs]->initialise(PROC_CTFFIND);
		browse_grp[nr_browse_tabs]->end();
		nr_browse_tabs++;

		browse_grp[nr_browse_tabs] = new Fl_Group(WCOL0, 2, 550, 615-MENUHEIGHT);
		browser->add("Manual picking");
		gui_jobwindows[nr_browse_tabs] = new JobWindow();
		gui_jobwindows[nr_browse_tabs]->initialise(PROC_MANUALPICK);
		browse_grp[nr_browse_tabs]->end();
		nr_browse_tabs++;

		browse_grp[nr_browse_tabs] = new Fl_Group(WCOL0, 2, 550, 615-MENUHEIGHT);
		browser->add("Auto-picking");
		gui_jobwindows[nr_browse_tabs] = new JobWindow();
		gui_jobwindows[nr_browse_tabs]->initialise(PROC_AUTOPICK);
		browse_grp[nr_browse_tabs]->end();
		nr_browse_tabs++;

		browse_grp[nr_browse_tabs] = new Fl_Group(WCOL0, 2, 550, 615-MENUHEIGHT);
		browser->add("Particle extraction");
		gui_jobwindows[nr_browse_tabs] = new JobWindow();
		gui_jobwindows[nr_browse_tabs]->initialise(PROC_EXTRACT);
		browse_grp[nr_browse_tabs]->end();
		nr_browse_tabs++;

		browse_grp[nr_browse_tabs] = new Fl_Group(WCOL0, 2, 550, 615-MENUHEIGHT);
		browser->add("2D classification");
		gui_jobwindows[nr_browse_tabs] = new JobWindow();
		gui_jobwindows[nr_browse_tabs]->initialise(PROC_2DCLASS);
		browse_grp[nr_browse_tabs]->end();
		nr_browse_tabs++;

	}

	browse_grp[nr_browse_tabs] = new Fl_Group(WCOL0, 2, 550, 615-MENUHEIGHT);
	browser->add("3D initial reference");
	gui_jobwindows[nr_browse_tabs] = new JobWindow();
	gui_jobwindows[nr_browse_tabs]->initialise(PROC_INIMODEL, _do_tomo);
	browse_grp[nr_browse_tabs]->end();
	nr_browse_tabs++;

	browse_grp[nr_browse_tabs] = new Fl_Group(WCOL0, 2, 550, 615-MENUHEIGHT);
	browser->add("3D classification");
	gui_jobwindows[nr_browse_tabs] = new JobWindow();
	gui_jobwindows[nr_browse_tabs]->initialise(PROC_3DCLASS, _do_tomo);
	browse_grp[nr_browse_tabs]->end();
	nr_browse_tabs++;

	browse_grp[nr_browse_tabs] = new Fl_Group(WCOL0, 2, 550, 615-MENUHEIGHT);
	browser->add("3D auto-refine");
	gui_jobwindows[nr_browse_tabs] = new JobWindow();
	gui_jobwindows[nr_browse_tabs]->initialise(PROC_3DAUTO, _do_tomo);
	browse_grp[nr_browse_tabs]->end();
	nr_browse_tabs++;

	browse_grp[nr_browse_tabs] = new Fl_Group(WCOL0, 2, 550, 615-MENUHEIGHT);
	browser->add("3D multi-body");
	gui_jobwindows[nr_browse_tabs] = new JobWindow();
	gui_jobwindows[nr_browse_tabs]->initialise(PROC_MULTIBODY);
	browse_grp[nr_browse_tabs]->end();
	nr_browse_tabs++;

	browse_grp[nr_browse_tabs] = new Fl_Group(WCOL0, 2, 550, 615-MENUHEIGHT);
	browser->add("Subset selection");
	gui_jobwindows[nr_browse_tabs] = new JobWindow();
	gui_jobwindows[nr_browse_tabs]->initialise(PROC_CLASSSELECT);
	browse_grp[nr_browse_tabs]->end();
	nr_browse_tabs++;

	if (_do_tomo)
	{
		browse_grp[nr_browse_tabs] = new Fl_Group(WCOL0, 2, 550, 615-MENUHEIGHT);
		browser->add("Reconstruct particle");
		gui_jobwindows[nr_browse_tabs] = new JobWindow();
		gui_jobwindows[nr_browse_tabs]->initialise(PROC_TOMO_RECONSTRUCT);
		browse_grp[nr_browse_tabs]->end();
		nr_browse_tabs++;
        
		browse_grp[nr_browse_tabs] = new Fl_Group(WCOL0, 2, 550, 615-MENUHEIGHT);
		browser->add("CTF refinement");
		gui_jobwindows[nr_browse_tabs] = new JobWindow();
		gui_jobwindows[nr_browse_tabs]->initialise(PROC_TOMO_CTFREFINE);
		browse_grp[nr_browse_tabs]->end();
		nr_browse_tabs++;

		browse_grp[nr_browse_tabs] = new Fl_Group(WCOL0, 2, 550, 615-MENUHEIGHT);
		browser->add("Bayesian polishing");
		gui_jobwindows[nr_browse_tabs] = new JobWindow();
		gui_jobwindows[nr_browse_tabs]->initialise(PROC_TOMO_ALIGN);
		browse_grp[nr_browse_tabs]->end();
		nr_browse_tabs++;
	}
	else
	{

		browse_grp[nr_browse_tabs] = new Fl_Group(WCOL0, 2, 550, 615-MENUHEIGHT);
		browser->add("CTF refinement");
		gui_jobwindows[nr_browse_tabs] = new JobWindow();
		gui_jobwindows[nr_browse_tabs]->initialise(PROC_CTFREFINE);
		browse_grp[nr_browse_tabs]->end();
		nr_browse_tabs++;

		browse_grp[nr_browse_tabs] = new Fl_Group(WCOL0, 2, 550, 615-MENUHEIGHT);
		browser->add("Bayesian polishing");
		gui_jobwindows[nr_browse_tabs] = new JobWindow();
		gui_jobwindows[nr_browse_tabs]->initialise(PROC_MOTIONREFINE);
		browse_grp[nr_browse_tabs]->end();
		nr_browse_tabs++;

        browse_grp[nr_browse_tabs] = new Fl_Group(WCOL0, 2, 550, 615-MENUHEIGHT);
        browser->add("DynaMight flexibility");
        gui_jobwindows[nr_browse_tabs] = new JobWindow();
        gui_jobwindows[nr_browse_tabs]->initialise(PROC_DYNAMIGHT);
        browse_grp[nr_browse_tabs]->end();
        nr_browse_tabs++;

	}

	browse_grp[nr_browse_tabs] = new Fl_Group(WCOL0, 2, 550, 615-MENUHEIGHT);
	browser->add("Mask creation");
	gui_jobwindows[nr_browse_tabs] = new JobWindow();
	gui_jobwindows[nr_browse_tabs]->initialise(PROC_MASKCREATE);
	browse_grp[nr_browse_tabs]->end();
	nr_browse_tabs++;

	browse_grp[nr_browse_tabs] = new Fl_Group(WCOL0, 2, 550, 615-MENUHEIGHT);
	browser->add("Join star files");
	gui_jobwindows[nr_browse_tabs] = new JobWindow();
	gui_jobwindows[nr_browse_tabs]->initialise(PROC_JOINSTAR);
	browse_grp[nr_browse_tabs]->end();
	nr_browse_tabs++;

	if (!_do_tomo)
    {
        browse_grp[nr_browse_tabs] = new Fl_Group(WCOL0, 2, 550, 615-MENUHEIGHT);
        browser->add("Particle subtraction");
        gui_jobwindows[nr_browse_tabs] = new JobWindow();
        gui_jobwindows[nr_browse_tabs]->initialise(PROC_SUBTRACT);
        browse_grp[nr_browse_tabs]->end();
        nr_browse_tabs++;
    }
    
	browse_grp[nr_browse_tabs] = new Fl_Group(WCOL0, 2, 550, 615-MENUHEIGHT);
	browser->add("Post-processing");
	gui_jobwindows[nr_browse_tabs] = new JobWindow();
	gui_jobwindows[nr_browse_tabs]->initialise(PROC_POST, _do_tomo);
	browse_grp[nr_browse_tabs]->end();
	nr_browse_tabs++;

	browse_grp[nr_browse_tabs] = new Fl_Group(WCOL0, 2, 550, 615-MENUHEIGHT);
	browser->add("Local resolution");
	gui_jobwindows[nr_browse_tabs] = new JobWindow();
	gui_jobwindows[nr_browse_tabs]->initialise(PROC_RESMAP);
	browse_grp[nr_browse_tabs]->end();
	nr_browse_tabs++;

    browse_grp[nr_browse_tabs] = new Fl_Group(WCOL0, 2, 550, 615-MENUHEIGHT);
    browser->add("ModelAngelo building");
    gui_jobwindows[nr_browse_tabs] = new JobWindow();
    gui_jobwindows[nr_browse_tabs]->initialise(PROC_MODELANGELO);
    browse_grp[nr_browse_tabs]->end();
    nr_browse_tabs++;

	browse_grp[nr_browse_tabs] = new Fl_Group(WCOL0, 2, 550, 615-MENUHEIGHT);
	browser->add("External");
	gui_jobwindows[nr_browse_tabs] = new JobWindow();
	gui_jobwindows[nr_browse_tabs]->initialise(PROC_EXTERNAL);
	browse_grp[nr_browse_tabs]->end();
	nr_browse_tabs++;

	browser->callback(cb_select_browsegroup, this);
	browser->end();
	browser->select(1); // just start from the beginning

	// Normalize browse_grp[t] bounds and disable automatic FLTK child stretching
	for (int t = 0; t < nr_browse_tabs; t++)
	{
		browse_grp[t]->resizable(NULL);
		browse_grp[t]->resize(WCOL0, 2, GUIWIDTH - WCOL0 - 4, h - 92);
	}

	// Top action buttons live directly on GuiMainWindow (outside pipeliner_grp)
	schedule_button = new Fl_Button(GUIWIDTH - 320, h - 90, 100, 32, "Schedule");
	schedule_button->color(GUI_BUTTON_DARK_COLOR);
	schedule_button->labelcolor(NEON_FG_TEXT);
	schedule_button->labelfont(FL_HELVETICA_BOLD);
	schedule_button->labelsize(13);
	schedule_button->callback(cb_schedule, this);
	if (maingui_do_read_only)
		schedule_button->deactivate();

	print_CL_button = new Fl_Button(GUIWIDTH - 215, h - 90, 100, 32, "Check command");
	print_CL_button->color(GUI_BUTTON_DARK_COLOR);
	print_CL_button->labelcolor(NEON_FG_TEXT);
	print_CL_button->labelsize(11);
	print_CL_button->callback(cb_print_cl, this);

	run_button = new Fl_Button(GUIWIDTH - 110, h - 90, 100, 32, "Run!");
	run_button->color(GUI_RUNBUTTON_COLOR);
	run_button->labelcolor(NEON_FG_TEXT);
	run_button->labelfont(FL_HELVETICA_BOLD);
	run_button->labelsize(15);
	run_button->callback(cb_run, this);
	if (maingui_do_read_only)
		run_button->deactivate();

	// A) Pipeliner part of the GUI (strictly bounded to y >= GUIHEIGHT_EXT_START)
	pipeliner_grp = new Fl_Group(0, GUIHEIGHT_EXT_START, win_w, std::max(200, win_h - GUIHEIGHT_EXT_START));
	pipeliner_grp->resizable(NULL);
	pipeliner_grp->begin();

	expand_stdout_button = new Fl_Button(XJOBCOL1, GUIHEIGHT_EXT_START, 85, MENUHEIGHT, "I/O view");
	expand_stdout_button->color(GUI_BUTTON_COLOR);
	expand_stdout_button->labelcolor(NEON_FG_TEXT);
	expand_stdout_button->callback(cb_toggle_expand_stdout, this);

	menubar2 = new Fl_Menu_Bar(XJOBCOL1 + 87, GUIHEIGHT_EXT_START, 95, MENUHEIGHT);
	menubar2->color(GUI_BUTTON_COLOR);
	menubar2->textcolor(NEON_FG_TEXT);
	menubar2->add("Job actions/Edit Note", 0, cb_edit_note, this);
	if (!maingui_do_read_only)
	{
		menubar2->add("Job actions/Alias", 0, cb_set_alias, this);
		menubar2->add("Job actions/Overwrite", 0, cb_toggle_overwrite_continue, this);
		menubar2->add("Job actions/Abort running", 0, cb_abort, this);
		menubar2->add("Job actions/Mark as finished", 0, cb_mark_as_finished, this);
		menubar2->add("Job actions/Mark as failed", 0, cb_mark_as_failed, this);
		menubar2->add("Job actions/Gentle clean", 0, cb_gentle_cleanup, this);
		menubar2->add("Job actions/Harsh clean", 0, cb_harsh_cleanup, this);
		menubar2->add("Job actions/Delete", 0, cb_delete, this);
	}

	// Fl_input with the alias of the new job (or the name of an existing one)
	alias_current_job = new Fl_Input(XJOBCOL2, GUIHEIGHT_EXT_START + 3, JOBCOLWIDTH, MENUHEIGHT - 6, "Current:");
	alias_current_job->color(GUI_INPUT_COLOR);
	alias_current_job->textcolor(NEON_FG_TEXT);
	alias_current_job->labelcolor(NEON_FG_MUTED);

	// Choice dropdown for displaying input/output nodes
	display_io_node = new Fl_Choice(XJOBCOL3 + 50, GUIHEIGHT_EXT_START + 3, 200, MENUHEIGHT - 6);
	display_io_node->label("Display:");
	display_io_node->labelcolor(NEON_FG_MUTED);
	display_io_node->color(GUI_BUTTON_COLOR);
	display_io_node->textcolor(NEON_FG_TEXT);
	display_io_node->callback(cb_display_io_node, this);

	pipeliner_jobs_grp = new Fl_Group(0, GUIHEIGHT_EXT_START2, win_w, std::max(160, win_h - GUIHEIGHT_EXT_START2));
	pipeliner_jobs_grp->resizable(NULL);
	pipeliner_jobs_grp->begin();

	// Crisp Fl_Box headers (replaces 5 leaked Fl_Text_Buffer + Fl_Text_Display widgets)
	hdr_finished = new Fl_Box(XJOBCOL1, GUIHEIGHT_EXT_START2, JOBCOLWIDTH / 2, 22, "Finished jobs");
	hdr_finished->align(FL_ALIGN_LEFT | FL_ALIGN_INSIDE);
	hdr_finished->labelfont(FL_HELVETICA_BOLD);
	hdr_finished->labelcolor(NEON_CYAN);

	finished_filter_input = new Fl_Input(XJOBCOL1 + JOBCOLWIDTH / 2 + 4, GUIHEIGHT_EXT_START2, JOBCOLWIDTH / 2 - 4, 22, "Filter:");
	finished_filter_input->color(NEON_BG_DEEP);
	finished_filter_input->textcolor(NEON_FG_TEXT);
	finished_filter_input->labelcolor(NEON_FG_MUTED);
	finished_filter_input->when(FL_WHEN_CHANGED);
	finished_filter_input->tooltip("Filter finished jobs by job number, type, or alias");
	finished_filter_input->callback(cb_finished_filter, this);

	finished_job_browser = new Fl_Select_Browser(XJOBCOL1, GUIHEIGHT_EXT_START2 + 24, JOBCOLWIDTH, JOBHEIGHT + 25);
	finished_job_browser->color(NEON_BG_DEEP);
	finished_job_browser->textcolor(NEON_FG_TEXT);
	finished_job_browser->callback(cb_select_finished_job, this);
	finished_job_browser->textsize(RLN_FONTSIZE - 1);
	finished_job_browser->end();

	hdr_running = new Fl_Box(XJOBCOL2, GUIHEIGHT_EXT_START2, JOBCOLWIDTH, 22, "Running jobs");
	hdr_running->align(FL_ALIGN_LEFT | FL_ALIGN_INSIDE);
	hdr_running->labelfont(FL_HELVETICA_BOLD);
	hdr_running->labelcolor(NEON_MAGENTA);
	running_job_browser = new Fl_Select_Browser(XJOBCOL2, GUIHEIGHT_EXT_START2 + 24, JOBCOLWIDTH, JOBHALFHEIGHT);
	running_job_browser->color(NEON_BG_DEEP);
	running_job_browser->textcolor(NEON_FG_TEXT);
	running_job_browser->callback(cb_select_running_job, this);
	running_job_browser->textsize(RLN_FONTSIZE - 1);
	running_job_browser->end();

	hdr_scheduled = new Fl_Box(XJOBCOL2, GUIHEIGHT_EXT_START2 + JOBHALFHEIGHT + 24, JOBCOLWIDTH, 22, "Scheduled jobs");
	hdr_scheduled->align(FL_ALIGN_LEFT | FL_ALIGN_INSIDE);
	hdr_scheduled->labelfont(FL_HELVETICA_BOLD);
	hdr_scheduled->labelcolor(NEON_FG_MUTED);
	scheduled_job_browser = new Fl_Select_Browser(XJOBCOL2, GUIHEIGHT_EXT_START2 + 24 + JOBHALFHEIGHT + 24, JOBCOLWIDTH, JOBHALFHEIGHT);
	scheduled_job_browser->color(NEON_BG_DEEP);
	scheduled_job_browser->textcolor(NEON_FG_TEXT);
	scheduled_job_browser->callback(cb_select_scheduled_job, this);
	scheduled_job_browser->textsize(RLN_FONTSIZE - 1);

	hdr_input = new Fl_Box(XJOBCOL3, GUIHEIGHT_EXT_START2, JOBCOLWIDTH, 22, "Input to this job");
	hdr_input->align(FL_ALIGN_LEFT | FL_ALIGN_INSIDE);
	hdr_input->labelfont(FL_HELVETICA_BOLD);
	hdr_input->labelcolor(NEON_FG_MUTED);
	input_job_browser = new Fl_Select_Browser(XJOBCOL3, GUIHEIGHT_EXT_START2 + 24, JOBCOLWIDTH, JOBHALFHEIGHT);
	input_job_browser->color(NEON_BG_DEEP);
	input_job_browser->textcolor(NEON_FG_TEXT);
	input_job_browser->callback(cb_select_input_job, this);
	input_job_browser->textsize(RLN_FONTSIZE - 1);

	hdr_output = new Fl_Box(XJOBCOL3, GUIHEIGHT_EXT_START2 + JOBHALFHEIGHT + 24, JOBCOLWIDTH, 22, "Output from this job");
	hdr_output->align(FL_ALIGN_LEFT | FL_ALIGN_INSIDE);
	hdr_output->labelfont(FL_HELVETICA_BOLD);
	hdr_output->labelcolor(NEON_FG_MUTED);
	output_job_browser = new Fl_Select_Browser(XJOBCOL3, GUIHEIGHT_EXT_START2 + 24 + JOBHALFHEIGHT + 24, JOBCOLWIDTH, JOBHALFHEIGHT);
	output_job_browser->color(NEON_BG_DEEP);
	output_job_browser->textcolor(NEON_FG_TEXT);
	output_job_browser->callback(cb_select_output_job, this);
	output_job_browser->textsize(RLN_FONTSIZE - 1);

	// Draggable splitter between job lists and stdout/stderr logs
	log_splitter = new relion_neon::NeonSplitter(XJOBCOL1, GUIHEIGHT_EXT_START2 + JOBHEIGHT + 46, win_w - 20, 8, cb_splitter_drag, this);

	// Display stdout and stderr of jobs
	textbuff_stdout = new Fl_Text_Buffer();
	textbuff_stderr = new Fl_Text_Buffer();
	textbuff_stdout->transcoding_warning_action = NULL;
	textbuff_stderr->transcoding_warning_action = NULL;
	disp_stdout = new StdOutDisplay(XJOBCOL1, GUIHEIGHT_EXT_START2 + JOBHEIGHT + STDOUT_Y - 5, win_w - 20, 105);
	disp_stderr = new StdOutDisplay(XJOBCOL1, GUIHEIGHT_EXT_START2 + JOBHEIGHT + STDERR_Y - 5, win_w - 20, 50);
	disp_stdout->fn_file = "run.out";
	disp_stderr->fn_file = "run.err";
	textbuff_stdout->text("stdout will go here; double-click this window to open stdout in a separate window");
	textbuff_stderr->text("stderr will go here; double-click this window to open stderr in a separate window");
	disp_stdout->buffer(textbuff_stdout);
	disp_stderr->buffer(textbuff_stderr);
	disp_stdout->color(NEON_BG_DEEP);
	disp_stderr->color(NEON_BG_DEEP);
	disp_stdout->textcolor(NEON_FG_TEXT);
	disp_stderr->textcolor(NEON_ERR_CORAL);
	disp_stdout->textfont(FL_COURIER);
	disp_stderr->textfont(FL_COURIER);
	disp_stdout->textsize(RLN_FONTSIZE - 1);
	disp_stderr->textsize(RLN_FONTSIZE - 1);
	disp_stdout->wrap_mode(Fl_Text_Display::WRAP_AT_BOUNDS, 0);
	disp_stderr->wrap_mode(Fl_Text_Display::WRAP_AT_BOUNDS, 0);
	disp_stdout->scrollbar_width(0);
	disp_stderr->scrollbar_width(0);

	pipeliner_jobs_grp->end();
	pipeliner_grp->end();

	pipeliner_grp->show();

	expand_stdout_grp = new Fl_Group(0, GUIHEIGHT_EXT_START2, win_w, std::max(160, win_h - GUIHEIGHT_EXT_START2));
	expand_stdout_grp->resizable(NULL);
	expand_stdout_grp->begin();

	disp_expand_stdout = new StdOutDisplay(XJOBCOL1, GUIHEIGHT_EXT_START2 - 5, win_w - 20, 300);
	disp_expand_stderr = new StdOutDisplay(XJOBCOL1, GUIHEIGHT_EXT_START2 - 5 + 305, win_w - 20, 85);
	disp_expand_stdout->fn_file = "run.out";
	disp_expand_stderr->fn_file = "run.err";
	disp_expand_stdout->buffer(textbuff_stdout);
	disp_expand_stderr->buffer(textbuff_stderr);
	disp_expand_stdout->color(NEON_BG_DEEP);
	disp_expand_stderr->color(NEON_BG_DEEP);
	disp_expand_stdout->textcolor(NEON_FG_TEXT);
	disp_expand_stderr->textcolor(NEON_ERR_CORAL);
	disp_expand_stdout->textfont(FL_COURIER);
	disp_expand_stderr->textfont(FL_COURIER);
	disp_expand_stdout->textsize(RLN_FONTSIZE - 1);
	disp_expand_stderr->textsize(RLN_FONTSIZE - 1);
	disp_expand_stdout->wrap_mode(Fl_Text_Display::WRAP_AT_BOUNDS, 0);
	disp_expand_stderr->wrap_mode(Fl_Text_Display::WRAP_AT_BOUNDS, 0);
	disp_expand_stdout->scrollbar_width(0);
	disp_expand_stderr->scrollbar_width(0);

	expand_stdout_grp->end();

	if (!show_expand_stdout) expand_stdout_grp->hide();

	this->end();
	this->resizable(this);

	// Fill the actual browsers
	fillRunningJobLists();
	fillStdOutAndErr();

	// Mechanism to update stdout and stderr continuously and also update the JobLists
	// Also exit the GUI if it has been idle for too long
	update_every_sec = _update_every_sec;
	exit_after_sec = (float)_exit_after_sec;
	if (update_every_sec > 0)
		Fl::add_timeout(update_every_sec, Gui_Timer_CB, (void*)this);

	cb_show_initial_screen_i();

	// Set and activate current selection from side-browser
	cb_select_browsegroup_i(true); // make default active; true is used to show_initial_screen
	is_main_continue = false; // default is a new run

	// Apply initial scale & responsive layout
	applyScale(ui_scale, false);
	syncNeonMenuState();
}

void GuiMainWindow::resize(int X, int Y, int W, int H)
{
	Fl_Widget *saved_r = this->resizable();
	this->resizable(NULL);
	Fl_Double_Window::resize(X, Y, W, H);
	this->resizable(saved_r);
	layoutWidgets(W, H);
}

void GuiMainWindow::layoutWidgets(int W, int H)
{
	const double s = ui_scale;
	const int pad = 10;
	const int left_w = relion_neon::scaled(WCOL0);
	const int menu_h = relion_neon::scaled(MENUHEIGHT);
	const int btn_h = relion_neon::scaled(32);
	const int top_h = relion_neon::scaled(GUIHEIGHT_EXT_START);
	const int form_h = std::max(140, top_h - btn_h - 10);
	const int right_x = left_w;
	const int right_w = std::max(360, W - left_w - 4);

	if (menubar)
		menubar->resize(0, 0, left_w - 4, menu_h);
	if (browser)
		browser->resize(pad, menu_h + 5, left_w - 2 * pad, std::max(120, top_h - menu_h - 11));

	if (background_grp)
	{
		background_grp->resize(right_x, 2, right_w, form_h);
		if (welcome_box)
			welcome_box->resize(right_x + 4, 4, std::max(100, right_w - 8), std::max(80, form_h - 4));
		background_grp->init_sizes();
	}

	for (int t = 0; t < nr_browse_tabs; t++)
	{
		if (browse_grp[t])
		{
			browse_grp[t]->resize(right_x, 2, right_w, form_h);
			browse_grp[t]->init_sizes();
		}
		if (gui_jobwindows[t])
			gui_jobwindows[t]->rescaleLayout(right_x, 2, right_w, form_h, s);
	}

	// Action buttons right-aligned along the bottom of the top job panel
	const int act_y = top_h - btn_h - 5;
	const int run_w = relion_neon::scaled(106);
	const int chk_w = relion_neon::scaled(114);
	const int sch_w = relion_neon::scaled(100);
	if (run_button)
		run_button->resize(W - pad - run_w, act_y, run_w, btn_h);
	if (print_CL_button)
		print_CL_button->resize(W - pad - run_w - 6 - chk_w, act_y, chk_w, btn_h);
	if (schedule_button)
		schedule_button->resize(W - pad - run_w - 6 - chk_w - 6 - sch_w, act_y, sch_w, btn_h);

	// Bottom section: pipeliner toolbar + (browsers + splitter + logs) or expanded logs
	const int bar_y = top_h;
	const int bar_h = menu_h;
	const int bot_h = std::max(160, H - bar_y);
	if (pipeliner_grp)
		pipeliner_grp->resize(0, bar_y, W, bot_h);

	const int io_btn_w = relion_neon::scaled(88);
	const int act_menu_w = relion_neon::scaled(104);
	const int disp_w = relion_neon::scaled(210);
	const int cur_lbl_w = relion_neon::scaled(64);
	const int disp_lbl_w = relion_neon::scaled(62);
	if (expand_stdout_button)
		expand_stdout_button->resize(pad, bar_y, io_btn_w, bar_h);
	if (menubar2)
		menubar2->resize(pad + io_btn_w + 4, bar_y, act_menu_w, bar_h);

	int cur_x = pad + io_btn_w + 4 + act_menu_w + cur_lbl_w;
	int disp_x = W - pad - disp_w;
	int cur_w = std::max(100, disp_x - disp_lbl_w - 8 - cur_x);
	if (alias_current_job)
		alias_current_job->resize(cur_x, bar_y + 3, cur_w, bar_h - 6);
	if (display_io_node)
		display_io_node->resize(disp_x, bar_y + 3, disp_w, bar_h - 6);

	const int content_y = bar_y + bar_h + 6;
	const int content_h = std::max(120, H - content_y - 6);

	if (pipeliner_jobs_grp)
		pipeliner_jobs_grp->resize(0, content_y, W, content_h);

	const int split_h = 8;
	int min_jobs_h = relion_neon::scaled(110);
	int min_logs_h = relion_neon::scaled(84);
	if (content_h < min_jobs_h + min_logs_h + split_h)
	{
		int avail = std::max(40, content_h - split_h);
		min_jobs_h = (avail * 56) / 100;
		min_logs_h = avail - min_jobs_h;
	}
	int jobs_h = (int)std::lround((double)content_h * splitter_ratio);
	int max_jobs_h = std::max(min_jobs_h, content_h - min_logs_h - split_h);
	if (jobs_h < min_jobs_h) jobs_h = min_jobs_h;
	if (jobs_h > max_jobs_h) jobs_h = max_jobs_h;

	const int col_gap = 10;
	const int col_w = std::max(160, (W - 2 * pad - 2 * col_gap) / 3);
	const int col1_x = pad;
	const int col2_x = col1_x + col_w + col_gap;
	const int col3_x = col2_x + col_w + col_gap;
	const int col3_w = std::max(160, W - pad - col3_x);
	const int hdr_h = relion_neon::scaled(22);

	// Col 1: Finished jobs + Filter input
	const int flt_lbl_w = relion_neon::scaled(42);
	const int hdr1_max = std::max(relion_neon::scaled(64), col_w - flt_lbl_w - 60);
	const int hdr1_w = std::min(hdr1_max, std::max(relion_neon::scaled(72), col_w / 2 - 14));
	const int flt_x = col1_x + hdr1_w + flt_lbl_w;
	const int flt_w = std::max(40, col1_x + col_w - flt_x);
	if (hdr_finished)
		hdr_finished->resize(col1_x, content_y, hdr1_w, hdr_h);
	if (finished_filter_input)
		finished_filter_input->resize(flt_x, content_y, flt_w, hdr_h);
	if (finished_job_browser)
		finished_job_browser->resize(col1_x, content_y + hdr_h + 2, col_w, std::max(50, jobs_h - hdr_h - 4));

	// Col 2 & 3: Upper/lower split
	const int half_total = std::max(40, jobs_h - 2 * hdr_h - 8);
	const int upper_h = half_total / 2;
	const int lower_h = half_total - upper_h;
	const int lower_hdr_y = content_y + hdr_h + 2 + upper_h + 4;

	if (hdr_running)
		hdr_running->resize(col2_x, content_y, col_w, hdr_h);
	if (running_job_browser)
		running_job_browser->resize(col2_x, content_y + hdr_h + 2, col_w, upper_h);
	if (hdr_scheduled)
		hdr_scheduled->resize(col2_x, lower_hdr_y, col_w, hdr_h);
	if (scheduled_job_browser)
		scheduled_job_browser->resize(col2_x, lower_hdr_y + hdr_h + 2, col_w, lower_h);

	if (hdr_input)
		hdr_input->resize(col3_x, content_y, col3_w, hdr_h);
	if (input_job_browser)
		input_job_browser->resize(col3_x, content_y + hdr_h + 2, col3_w, upper_h);
	if (hdr_output)
		hdr_output->resize(col3_x, lower_hdr_y, col3_w, hdr_h);
	if (output_job_browser)
		output_job_browser->resize(col3_x, lower_hdr_y + hdr_h + 2, col3_w, lower_h);

	// Draggable horizontal splitter
	const int split_y = content_y + jobs_h;
	if (log_splitter)
		log_splitter->resize(pad, split_y, W - 2 * pad, split_h);

	// Stdout & stderr logs below splitter
	const int logs_y = split_y + split_h + 2;
	const int logs_h = std::max(50, content_y + content_h - logs_y);
	const int out_h = std::max(26, (logs_h * 66) / 100);
	const int err_h = std::max(20, logs_h - out_h - 4);
	if (disp_stdout)
		disp_stdout->resize(pad, logs_y, W - 2 * pad, out_h);
	if (disp_stderr)
		disp_stderr->resize(pad, logs_y + out_h + 4, W - 2 * pad, err_h);

	if (pipeliner_jobs_grp) pipeliner_jobs_grp->init_sizes();
	if (pipeliner_grp) pipeliner_grp->init_sizes();

	// Expanded I/O view
	if (expand_stdout_grp)
	{
		expand_stdout_grp->resize(0, content_y, W, content_h);
		const int exp_out_h = std::max(40, (content_h * 74) / 100);
		const int exp_err_h = std::max(24, content_h - exp_out_h - 6);
		if (disp_expand_stdout)
			disp_expand_stdout->resize(pad, content_y, W - 2 * pad, exp_out_h);
		if (disp_expand_stderr)
			disp_expand_stderr->resize(pad, content_y + exp_out_h + 6, W - 2 * pad, exp_err_h);
		expand_stdout_grp->init_sizes();
	}
}

void GuiMainWindow::applyScale(double new_scale, bool resize_win)
{
	ui_scale = relion_neon::clampUiScale(new_scale);
	relion_neon::setGlobalFontScale(ui_scale);
	fl_message_font(FL_HELVETICA, relion_neon::scaledFont(13));

	const int f_std = relion_neon::scaledFont(RLN_FONTSIZE);
	const int f_sm  = relion_neon::scaledFont(RLN_FONTSIZE - 1);
	const int f_xs  = relion_neon::scaledFont(11);

	if (menubar)  { menubar->textsize(f_std); menubar->labelsize(f_std); }
	if (menubar2) { menubar2->textsize(f_sm); menubar2->labelsize(f_sm); }
	if (browser)  browser->textsize(f_sm);

	if (schedule_button) schedule_button->labelsize(f_std);
	if (print_CL_button) print_CL_button->labelsize(f_xs);
	if (expand_stdout_button) expand_stdout_button->labelsize(f_sm);
	if (alias_current_job) { alias_current_job->textsize(f_sm); alias_current_job->labelsize(f_sm); }
	if (display_io_node) { display_io_node->textsize(f_sm); display_io_node->labelsize(f_sm); }
	if (finished_filter_input) { finished_filter_input->textsize(f_sm); finished_filter_input->labelsize(f_xs); }

	Fl_Box *hdrs[5] = {hdr_finished, hdr_running, hdr_scheduled, hdr_input, hdr_output};
	for (int i = 0; i < 5; i++)
		if (hdrs[i]) hdrs[i]->labelsize(f_sm);

	Fl_Select_Browser *brs[5] = {finished_job_browser, running_job_browser, scheduled_job_browser, input_job_browser, output_job_browser};
	for (int i = 0; i < 5; i++)
		if (brs[i]) brs[i]->textsize(f_sm);

	StdOutDisplay *disps[4] = {disp_stdout, disp_stderr, disp_expand_stdout, disp_expand_stderr};
	for (int i = 0; i < 4; i++)
		if (disps[i]) disps[i]->textsize(f_sm);

	if (run_button)
		run_button->labelsize((is_main_continue || do_overwrite_continue) ? relion_neon::scaledFont(13) : relion_neon::scaledFont(15));

	int min_w = relion_neon::scaled(860);
	int min_h = relion_neon::scaled(620);
	relion_neon::clampWindowToWorkArea(min_w, min_h);
	this->size_range(min_w, min_h);

	if (resize_win)
	{
		int target_w = std::max(min_w, relion_neon::scaled(960));
		int target_h = std::max(min_h, relion_neon::scaled(GUIHEIGHT_EXT));
		relion_neon::clampWindowToWorkArea(target_w, target_h);
		this->size(target_w, target_h);
	}
	else
	{
		layoutWidgets(w(), h());
	}
	this->redraw();
}

void GuiMainWindow::syncNeonMenuState()
{
	if (menubar == NULL)
		return;
	auto setToggle = [&](const char *path, bool checked) {
		const Fl_Menu_Item *item = menubar->find_item(path);
		if (item != NULL)
		{
			Fl_Menu_Item *m = const_cast<Fl_Menu_Item*>(item);
			if (checked) m->set(); else m->clear();
		}
	};

	const char *cache_mode_env = getenv("RELION_LOCAL_CACHE");
	int cache_mode = (cache_mode_env != NULL && cache_mode_env[0] != '\0') ? std::atoi(cache_mode_env) : 1;
	setToggle("Neon/Storage and Cache/Cache Mode: Auto on NFS (Default)", cache_mode == 1);
	setToggle("Neon/Storage and Cache/Cache Mode: Off (Legacy Scratch Only)", cache_mode <= 0);
	setToggle("Neon/Storage and Cache/Cache Mode: Live Self-Check (=2)", cache_mode >= 2);

	auto envDefaultOn = [](const char *name) -> bool {
		const char *v = getenv(name);
		return (v == NULL || v[0] == '\0') ? true : (std::atoi(v) > 0);
	};
	setToggle("Neon/Storage and Cache/Async 3D Checkpoints (Default: On)", envDefaultOn("RELION_ASYNC_3D_WRITE"));
	setToggle("Neon/Storage and Cache/1-Movie Look-Ahead Prefetch (Default: On)", envDefaultOn("RELION_MOVIE_PREFETCH"));
	setToggle("Neon/Storage and Cache/Local-Staged Parallel NFS Output (Default: On)", envDefaultOn("RELION_LOCAL_STAGE_OUT"));

	setToggle("Neon/Blush/Persistent GPU Daemon (Default: On)", !relion_neon::envFlagIsTrue("RELION_BLUSH_NO_DAEMON"));
	setToggle("Neon/Blush/Keep Blush Temp Files (Debug)", relion_neon::envFlagIsTrue("RELION_BLUSH_KEEP_FILES"));
	setToggle("Neon/Blush/torch.compile (Experimental)", relion_neon::envFlagIsTrue("RELION_BLUSH_COMPILE"));

	const char *prec_env = getenv("RELION_BLUSH_PRECISION");
	std::string prec = (prec_env != NULL) ? std::string(prec_env) : "";
	std::transform(prec.begin(), prec.end(), prec.begin(), [](unsigned char c){ return (char)std::tolower(c); });
	setToggle("Neon/Blush/Precision: FP32 Lossless (Default)", (prec.empty() || prec == "fp32" || prec == "float32"));
	setToggle("Neon/Blush/Precision: Auto (Microbenchmarked)", (prec == "auto"));
	setToggle("Neon/Blush/Precision: BF16 (Experimental)", (prec == "bf16" || prec == "bfloat16"));
	setToggle("Neon/Blush/Precision: FP16 (Experimental)", (prec == "fp16" || prec == "float16"));

	setToggle("Neon/UI Scale/100% (Compact)", ui_scale < 1.10);
	setToggle("Neon/UI Scale/120% (Comfortable)", ui_scale >= 1.10 && ui_scale < 1.30);
	setToggle("Neon/UI Scale/140% (Large, HiDPI)", ui_scale >= 1.30);

	setToggle("Neon/Refresh Rate/2 seconds (Default)", update_every_sec > 0 && update_every_sec <= 3);
	setToggle("Neon/Refresh Rate/5 seconds (Low-bandwidth SSH)", update_every_sec > 3);
	setToggle("Neon/Refresh Rate/Paused (Manual refresh)", update_every_sec <= 0);
}

static void Gui_Timer_CB(void *userdata)
{
	GuiMainWindow *o = (GuiMainWindow*)userdata;

	time_t now;
	time (&now);

	double dif = difftime (now, time_last_change);
	// If the GUI has been idle for too long, then exit
	if (dif > o->exit_after_sec)
	{
		std::cout << " The relion GUI has been idle for more than " << o->exit_after_sec << " seconds, exiting now... " << std::endl;
	exit(0);
	}

	// Update the stdout and stderr windows if we're currently pointing at a running job
	if (current_job >= 0 && current_job < (int)pipeline.processList.size() &&
	    pipeline.processList[current_job].status == PROC_RUNNING)
		o->fillStdOutAndErr();

	// Check for job completion whenever the pipeline changed OR any job is currently running.
	// checkProcessCompletion() only stat()s PROC_RUNNING jobs and performs zero pipeline I/O
	// or redraws unless a job actually finished/failed/aborted or PIPELINE_HAS_CHANGED exists.
	if (exists(PIPELINE_HAS_CHANGED))
	{
		o->updateJobLists();
		o->fillStdOutAndErr();
	}
	else if (!running_processes.empty() && pipeline.checkProcessCompletion())
	{
		o->fillRunningJobLists();
		o->fillToAndFromJobLists();
		o->fillStdOutAndErr();
	}

	// Refresh every so many seconds (if not paused)
	if (o->update_every_sec > 0)
		Fl::repeat_timeout(o->update_every_sec, Gui_Timer_CB, userdata);
}

void GuiMainWindow::clear()
{
	if (menubar != NULL)
	{
		delete menubar;
		menubar = NULL;
	}
	if (menubar2 != NULL)
	{
		delete menubar2;
		menubar2 = NULL;
	}
}

std::string GuiMainWindow::getJobNameForDisplay(Process &job)
{
	FileName result;
	FileName fn_pre, fn_jobnr, fn_post;

	if (!decomposePipelineFileName(job.name, fn_pre, fn_jobnr, fn_post))
	{
		result = job.name;
	}
	else
	{
		std::string numberonly = (fn_jobnr.afterFirstOf("b")).beforeFirstOf("/");
		if (job.alias != "None")
			result = numberonly + ": " + job.alias;
		else
			result = numberonly + ": " + job.name;
	}

	return result;
}

// Update the content of the finished, running and scheduled job lists
void GuiMainWindow::fillRunningJobLists()
{
	// Go back to the same positions in the vertical scroll bars of the job lists after updating...
	int mypos_running = running_job_browser->position();
	int mypos_scheduled = scheduled_job_browser->position();
	int mypos_finished = finished_job_browser->position();
	int myhpos_running = running_job_browser->hposition();
	int myhpos_scheduled = scheduled_job_browser->hposition();
	int myhpos_finished = finished_job_browser->hposition();

	// Clear whatever was in there
	finished_job_browser->clear();
	finished_processes.clear();
	running_job_browser->clear();
	running_processes.clear();
	scheduled_job_browser->clear();
	scheduled_processes.clear();

	// Optional case-insensitive filter for finished jobs
	std::string flt;
	if (finished_filter_input != NULL && finished_filter_input->value() != NULL)
	{
		flt = finished_filter_input->value();
		std::transform(flt.begin(), flt.end(), flt.begin(), [](unsigned char c){ return (char)std::tolower(c); });
	}
	auto matchesFilter = [&](const Process &p, const std::string &disp) -> bool {
		if (flt.empty()) return true;
		std::string hay = disp + " " + p.name + " " + p.alias;
		std::transform(hay.begin(), hay.end(), hay.begin(), [](unsigned char c){ return (char)std::tolower(c); });
		return hay.find(flt) != std::string::npos;
	};

	// Fill the finished Jobs browsers
	if (do_order_alphabetically)
	{
		// Only re-order the finished jobs!
		std::vector<std::pair<std::string,long int> > vp;
		for (long int i = pipeline.processList.size() -1; i >= 0; i--)
		{
			if (pipeline.processList[i].alias != "None")
				vp.push_back(std::make_pair(pipeline.processList[i].alias, i));
			else
				vp.push_back(std::make_pair(pipeline.processList[i].name, i));
		}
		// Sort on the first elements of the pairs
		std::sort(vp.begin(), vp.end());

		for (long int ip = 0; ip < (long int)vp.size(); ip++)
		{
			long int i = vp[ip].second;
			if (pipeline.processList[i].status == PROC_FINISHED_SUCCESS ||
			    pipeline.processList[i].status == PROC_FINISHED_FAILURE ||
			    pipeline.processList[i].status == PROC_FINISHED_ABORTED)
			{
				if (!matchesFilter(pipeline.processList[i], vp[ip].first))
					continue;
				finished_processes.push_back(i);
				if (pipeline.processList[i].status == PROC_FINISHED_SUCCESS)
					finished_job_browser->add(vp[ip].first.c_str());
				else if (pipeline.processList[i].status == PROC_FINISHED_ABORTED)
					finished_job_browser->add(("@C1@-@." + vp[ip].first).c_str());
				else
					finished_job_browser->add(("@C1@." + vp[ip].first).c_str());
			}
		}
	}
	else
	{
		// For finished jobs search backwards, so that last jobs are at the top
		for (long int i = pipeline.processList.size() -1; i >= 0; i--)
		{
			if (pipeline.processList[i].status == PROC_FINISHED_SUCCESS ||
			    pipeline.processList[i].status == PROC_FINISHED_FAILURE ||
			    pipeline.processList[i].status == PROC_FINISHED_ABORTED)
			{
				std::string disp = getJobNameForDisplay(pipeline.processList[i]);
				if (!matchesFilter(pipeline.processList[i], disp))
					continue;
				finished_processes.push_back(i);
				if (pipeline.processList[i].status == PROC_FINISHED_SUCCESS)
					finished_job_browser->add(disp.c_str());
				else if (pipeline.processList[i].status == PROC_FINISHED_ABORTED)
					finished_job_browser->add(("@C1@-@." + disp).c_str());
				else
					finished_job_browser->add(("@C1@." + disp).c_str());
			}
		}
	}

	// For running and scheduled jobs search forwards, so that last jobs are at the bottom
	for (long int i = 0; i < pipeline.processList.size(); i++)
	{
		if (pipeline.processList[i].status == PROC_RUNNING)
		{
			running_processes.push_back(i);
			running_job_browser->add((getJobNameForDisplay(pipeline.processList[i])).c_str());
		}
		else if (pipeline.processList[i].status == PROC_SCHEDULED)
		{
			scheduled_processes.push_back(i);
			scheduled_job_browser->add((getJobNameForDisplay(pipeline.processList[i])).c_str());
		}
	}

	running_job_browser->position(mypos_running);
	scheduled_job_browser->position(mypos_scheduled);
	finished_job_browser->position(mypos_finished);
	running_job_browser->hposition(myhpos_running);
	scheduled_job_browser->hposition(myhpos_scheduled);
	finished_job_browser->hposition(myhpos_finished);
}

void GuiMainWindow::fillToAndFromJobLists()
{
	display_io_node->clear();
	input_job_browser->clear();
	output_job_browser->clear();
	io_nodes.clear();
	input_processes.clear();
	output_processes.clear();

	if (current_job >= 0 && current_job < (int)pipeline.processList.size())
	{
		// Where do the input nodes come from?
		for (long int inode = 0; inode < (pipeline.processList[current_job]).inputNodeList.size(); inode++)
		{
			long int mynode = (pipeline.processList[current_job]).inputNodeList[inode];

			if (pipeline.nodeList[mynode].type.find(LABEL_MOVIES_CPIPE) == std::string::npos) // no display for movie rootname
			{
				FileName fnt = pipeline.nodeList[mynode].name;
				if (exists(fnt))
				{
					fnt = "in: " + fnt.afterLastOf("/");
					display_io_node->add(fnt.c_str());
					io_nodes.push_back(mynode);
				}
			}

			long int myproc = (pipeline.nodeList[mynode]).outputFromProcess;
			if (myproc >= 0)
			{
				// Check if this process was already there
				bool already_there = false;
				for (long int i = 0; i < input_processes.size(); i++)
				{
					if (myproc == input_processes[i])
					{
						already_there=true;
						break;
					}
				}
				if (!already_there)
				{
					input_processes.push_back(myproc);
					input_job_browser->add((getJobNameForDisplay(pipeline.processList[myproc])).c_str());
				}
			}
		}
		// Where do the output nodes lead to?
		for (long int inode = 0; inode < (pipeline.processList[current_job]).outputNodeList.size(); inode++)
		{
			long int mynode = (pipeline.processList[current_job]).outputNodeList[inode];
			FileName fnt = pipeline.nodeList[mynode].name;
			if (exists(fnt))
			{
				fnt = "out: " + fnt.afterLastOf("/");
				display_io_node->add(fnt.c_str());
				io_nodes.push_back(mynode);
			}

			long int nr_outputs = (pipeline.nodeList[mynode]).inputForProcessList.size();
			for (long int iproc = 0; iproc < nr_outputs; iproc++)
			{
				long int myproc =  (pipeline.nodeList[mynode]).inputForProcessList[iproc];
				// Check if this process was already there
				bool already_there = false;
				for (long int i = 0; i < output_processes.size(); i++)
				{
					if (myproc == output_processes[i])
					{
						already_there=true;
						break;
					}
				}
				if (!already_there)
				{
					output_processes.push_back(myproc);
					output_job_browser->add((getJobNameForDisplay(pipeline.processList[myproc])).c_str());
				}
			}
		}
	}
	if (display_io_node)
		display_io_node->textsize(relion_neon::scaledFont(RLN_FONTSIZE - 1));
}

void GuiMainWindow::fillStdOutAndErr()
{
	std::string fn_out;
	std::string fn_err;
	if (current_job >= 0 && current_job < (int)pipeline.processList.size())
	{
		std::string myroot = pipeline.processList[current_job].name;
		fn_out = myroot + "run.out";
		fn_err = myroot + "run.err";
	}

	// Pure C++ stat()-cached tail reader: zero system() shells, zero temp files on NAS,
	// and zero X11 redraws when run.out/run.err have not changed!
	std::string out_text;
	bool out_exists = false;
	if (relion_neon::readTailIfChanged(fn_out, 20, true, stdout_cache, out_text, out_exists))
	{
		if (out_exists)
		{
			textbuff_stdout->text(out_text.c_str());
			disp_stdout->insert_position(textbuff_stdout->length());
			disp_stdout->show_insert_position();
			disp_expand_stdout->insert_position(textbuff_stdout->length());
			disp_expand_stdout->show_insert_position();
		}
		else
		{
			textbuff_stdout->text("stdout will go here; double-click this window to open stdout in a separate window");
		}
	}

	std::string err_text;
	bool err_exists = false;
	if (relion_neon::readTailIfChanged(fn_err, 10, true, stderr_cache, err_text, err_exists))
	{
		if (err_exists)
		{
			textbuff_stderr->text(err_text.c_str());
			disp_stderr->insert_position(textbuff_stderr->length());
			disp_stderr->show_insert_position();
			disp_expand_stderr->insert_position(textbuff_stderr->length());
			disp_expand_stderr->show_insert_position();
		}
		else
		{
			textbuff_stderr->text("stderr will go here; double-click this window to open stderr in a separate window");
		}
	}
}

void GuiMainWindow::tickTimeLastChanged()
{
	time(&time_last_change);
}

void GuiMainWindow::updateJobLists()
{
	pipeline.checkProcessCompletion();
	fillRunningJobLists();
	fillToAndFromJobLists();
}

void GuiMainWindow::loadJobFromPipeline(int this_job)
{
	if (this_job < 0 || this_job >= (int)pipeline.processList.size())
		return;
	// Set the "static int" to which job we're currently pointing
	current_job = this_job;
	int itype = pipeline.processList[current_job].type;
	// The following line allows certain browse buttons to only open the current directory (using CURRENT_ODIR)
	current_browse_directory = pipeline.processList[current_job].name;

	// What type of job is this?
	bool found_tab = false;
	for ( int t=0; t<nr_browse_tabs; t++ )
	{
		if ( gui_jobwindows[t] != NULL && gui_jobwindows[t]->myjob.type == itype )
		{
			browser->value(t+1);
			found_tab = true;
			break;
		}
	}

	if (!found_tab)
	{
		fl_message("Warning: job type is not available in this GUI mode (SPA vs Tomo), only updating lower half of the GUI...");
	}
	else
	{
		// change GUI to the corresponding jobwindow
		cb_select_browsegroup_i();

		// Re-read the settings for this job and update the values inside the GUI
		int iwin = (browser->value() - 1);
		if (iwin >= 0 && iwin < nr_browse_tabs && gui_jobwindows[iwin] != NULL &&
		    gui_jobwindows[iwin]->myjob.read(pipeline.processList[current_job].name, is_main_continue))
		{
			gui_jobwindows[iwin]->updateMyGui();

			// Any job loaded from the pipeline will initially be set as a continuation job
			is_main_continue = true;
			cb_toggle_continue_i();
		}
		else
		{
			fl_message("Warning: unrecognised job type, only updating lower half of the GUI...");
		}
	}

    // Set the alias in the window
    alias_current_job->value((getJobNameForDisplay(pipeline.processList[current_job])).c_str());
    alias_current_job->position(0); //left-centered text in box

    // Update all job lists in the main GUI
    updateJobLists();

    // File the out and err windows
    fillStdOutAndErr();

}

void GuiMainWindow::cb_select_browsegroup(Fl_Widget* o, void* v)
{
	GuiMainWindow* T=(GuiMainWindow*)v;

	// When clicking the job browser on the left: reset current_job to -1 (i.e. a new job, not yet in the pipeline)
	current_job = -1;
	T->cb_select_browsegroup_i();
	run_button->activate();
}

void GuiMainWindow::cb_select_browsegroup_i(bool show_initial_screen)
{
	// Update timer
	tickTimeLastChanged();

	// Hide the initial screen
	is_showing_initial_screen = show_initial_screen;
	if (show_initial_screen)
		background_grp->show();
	else
		background_grp->hide();

	int iwin = (browser->value() - 1);
	if (iwin < 0 || iwin >= nr_browse_tabs) return;
	// Show the 'selected' group, hide the others
	for ( int t=0; t<nr_browse_tabs; t++ )
	{
		// During the initial screen: show a nice picture with some explanations
		if ( t == iwin && !show_initial_screen) // browser starts counting at 1...
		{
			browse_grp[t]->show();
		}
		else
		{
			browse_grp[t]->hide();
		}
	}

	// Update all job lists in the main GUI
	updateJobLists();

	is_main_continue = false;
	do_overwrite_continue = false;

	// If the GUI got changed, put that change into the joboption now
	gui_jobwindows[iwin]->updateMyJob();

	// toggle the continue status of this job
	cb_toggle_continue_i();

	alias_current_job->value("Give_alias_here");

	stdout_cache.invalidate();
	stderr_cache.invalidate();
	textbuff_stdout->text("stdout will go here; double-click this window to open stdout in a separate window");
	textbuff_stderr->text("stderr will go here; double-click this window to open stderr in a separate window");
}

void GuiMainWindow::cb_select_finished_job(Fl_Widget* o, void* v)
{
	GuiMainWindow* T=(GuiMainWindow*)v;
	T->cb_select_finished_job_i();
	run_button->activate();
}

void GuiMainWindow::cb_select_finished_job_i()
{
	// Update timer
	tickTimeLastChanged();

	// Show the 'selected' group, hide the others
	int idx = finished_job_browser->value() - 1;
	if (idx >= 0 && idx < (int)finished_processes.size()) // only if a non-empty line was selected
		loadJobFromPipeline(finished_processes[idx]);
}

void GuiMainWindow::cb_select_running_job(Fl_Widget* o, void* v)
{
	GuiMainWindow* T=(GuiMainWindow*)v;
	T->cb_select_running_job_i();
	run_button->activate();
}

void GuiMainWindow::cb_select_running_job_i()
{
	// Update timer
	tickTimeLastChanged();

	// Show the 'selected' group, hide the others
	int idx = running_job_browser->value() - 1;
	if (idx >= 0 && idx < (int)running_processes.size()) // only if a non-empty line was selected
		loadJobFromPipeline(running_processes[idx]);

}

void GuiMainWindow::cb_select_scheduled_job(Fl_Widget* o, void* v)
{
//	std::cout << "v = " << v << std::endl;
	GuiMainWindow* T=(GuiMainWindow*)v;
	T->cb_select_scheduled_job_i();
	run_button->activate();
}

void GuiMainWindow::cb_select_scheduled_job_i()
{
	// Update timer
	tickTimeLastChanged();

	// Show the 'selected' group, hide the others
	int idx = scheduled_job_browser->value() - 1;
	if (idx < 0 || idx >= (int)scheduled_processes.size()) return;

	// only if a non-empty line was selected
	loadJobFromPipeline(scheduled_processes[idx]);

}

void GuiMainWindow::cb_select_input_job(Fl_Widget* o, void* v)
{
	GuiMainWindow* T=(GuiMainWindow*)v;
	T->cb_select_input_job_i();
	run_button->activate();
}

void GuiMainWindow::cb_select_input_job_i()
{
	// Update timer
	tickTimeLastChanged();

	// Show the 'selected' group, hide the others
	int idx = input_job_browser->value() - 1;
	if (idx >= 0 && idx < (int)input_processes.size()) // only if a non-empty line was selected
	{
		loadJobFromPipeline(input_processes[idx]);
	}
}

void GuiMainWindow::cb_select_output_job(Fl_Widget* o, void* v)
{
	GuiMainWindow* T=(GuiMainWindow*)v;
	T->cb_select_output_job_i();
	run_button->activate();
}

void GuiMainWindow::cb_select_output_job_i()
{
	// Update timer
	tickTimeLastChanged();

	// Show the 'selected' group, hide the others
	int idx = output_job_browser->value() - 1;
	if (idx >= 0 && idx < (int)output_processes.size()) // only if a non-empty line was selected
		loadJobFromPipeline(output_processes[idx]);
}

void GuiMainWindow::cb_display_io_node(Fl_Widget* o, void* v)
{
	GuiMainWindow* T=(GuiMainWindow*)v;
	T->cb_display_io_node_i();
	run_button->activate();
}

void GuiMainWindow::cb_display_io_node_i()
{
	// Run relion_display on the output node
	int idx = display_io_node->value();
	if (idx < 0 || idx >= (int)io_nodes.size()) return;
	long int mynode = io_nodes[idx];
	if (mynode < 0 || mynode >= (long int)pipeline.nodeList.size()) return;
	std::string command;

	// Second line for backward compatibility with earlier alpha versions of relion-4.0....
	if (pipeline.nodeList[mynode].type.find(LABEL_COORDS_CPIPE) != std::string::npos)
	{

		// TODO: write error message saying this is no longer possible: use Continue to pick more/inspect results!
		FileName fn_suffix = pipeline.nodeList[mynode].name;

		// Get the name of the micrograph STAR file from reading the suffix file
		if (fn_suffix.getExtension() == "star")
		{
			if (!fn_suffix.contains("coords_suffix_"))
			{
				command="`which relion_manualpick` --i " + fn_suffix;
			}
			else
			{
				std::ifstream in(fn_suffix.data(), std::ios_base::in);
				FileName fn_star;
				in >> fn_star ;
				in.close();
				FileName fn_dirs = fn_suffix.beforeLastOf("/")+"/";
				fn_suffix = fn_suffix.afterLastOf("/").without("coords_suffix_");
				fn_suffix = fn_suffix.withoutExtension();
				// Launch the manualpicker...
				command="`which relion_manualpick` --i " + fn_star;
				command += " --pickname " + fn_suffix;
				command += " --odir " + fn_dirs;
			}
		}
		else
		{
			fl_message("Only coordinates in .star format, generated in the pipeline, can be displayed here.");
		}

		// A manualpicker jobwindow for display of micrographs....
		RelionJob manualpickjob;
		FileName fn_job = ".gui_manualpick";
		bool iscont=false;
		if (exists(fn_job+"job.star") || exists(fn_job+"run.job"))
		{
			manualpickjob.read(fn_job.c_str(), iscont, true); // true means do initialise

			command += " --scale " + manualpickjob.joboptions["micscale"].getString();
			command += " --sigma_contrast " + manualpickjob.joboptions["sigma_contrast"].getString();
			command += " --black " + manualpickjob.joboptions["black_val"].getString();
			command += " --white " + manualpickjob.joboptions["white_val"].getString();

            if (manualpickjob.joboptions["do_lines"].getBoolean())
            {
                command += " --pick_lines ";
            }
			else if (manualpickjob.joboptions["do_startend"].getBoolean())
			{
				command += " --pick_start_end ";
			}
			std::string error_message = "";
			float mylowpass = manualpickjob.joboptions["lowpass"].getNumber(error_message);
			if (error_message != "") {fl_message("joboption['lowpass'] %s", error_message.c_str()); return;}
			if (mylowpass > 0.)
				command += " --lowpass " + manualpickjob.joboptions["lowpass"].getString();

			float myhighpass = manualpickjob.joboptions["highpass"].getNumber(error_message);
			if (error_message != "") {fl_message("joboption['highpass'] %s", error_message.c_str()); return;}
			if (myhighpass > 0.)
				command += " --highpass " + manualpickjob.joboptions["highpass"].getString();

			float myangpix = manualpickjob.joboptions["angpix"].getNumber(error_message);
			if (error_message != "") {fl_message("joboption['angpix'] %s", error_message.c_str()); return;}
			if (myangpix > 0.)
				command += " --angpix " + manualpickjob.joboptions["angpix"].getString();

			command += " --particle_diameter " + manualpickjob.joboptions["diameter"].getString();
			if (manualpickjob.joboptions["do_fom_threshold"].getBoolean())
			{
				command += " --minimum_pick_fom " + manualpickjob.joboptions["minimum_pick_fom"].getString();
			}

			if (manualpickjob.joboptions["do_color"].getBoolean())
			{
				command += " --color_label " + manualpickjob.joboptions["color_label"].getString();
				command += " --blue " + manualpickjob.joboptions["blue_value"].getString();
				command += " --red " + manualpickjob.joboptions["red_value"].getString();
				if (manualpickjob.joboptions["fn_color"].getString().length() > 0)
					command += " --color_star " + manualpickjob.joboptions["fn_color"].getString();
			}
		}
		else
		{
			fl_message("WARNING: Using default of scale=0.25, sigma_contrast 3, lowpass 20A and circle diameter of 100A. \n Save a Manual picking job parameter file (using the Save jobs settings option from the Jobs menu) to use other settings. ");
			command += " --scale 0.25";
			command += " --sigma_contrast 3";
			command += " --lowpass 20";
			command += " --particle_diameter 100";
		}

		// Other arguments for extraction
		command += " " + manualpickjob.joboptions["other_args"].getString() + " &";
	}
    else if (pipeline.nodeList[mynode].type.find(LABEL_IMPORT_TOMOGRAMS) != std::string::npos ||
             pipeline.nodeList[mynode].type.find(LABEL_MOCORR_TOMOGRAMS) != std::string::npos ||
             pipeline.nodeList[mynode].type.find(LABEL_CTFFIND_TOMOGRAMS) != std::string::npos ||
             pipeline.nodeList[mynode].type.find(LABEL_TILTALIGN_TOMOGRAMS) != std::string::npos ||
             pipeline.nodeList[mynode].type.find(LABEL_EXCLUDE_TOMOGRAMS) != std::string::npos ||
             pipeline.nodeList[mynode].type.find(LABEL_RECONSTRUCT_TOMOGRAMS) != std::string::npos ||
             pipeline.nodeList[mynode].type.find(LABEL_DENOISE_TOMOGRAMS) != std::string::npos ||
             pipeline.nodeList[mynode].type.find(LABEL_CTFREFINE_TOMOGRAMS) != std::string::npos ||
             pipeline.nodeList[mynode].type.find(LABEL_FRAMEALIGN_TOMOGRAMS) != std::string::npos)
    {
        command = "`which relion_tiltseries_select`"
                  " --i " + pipeline.nodeList[mynode].name;

        RelionJob selecttiltseriesjob;
        FileName fn_job = ".gui_tomo_select_tiltseries";
        bool iscont = false;

        if (exists(fn_job + "job.star") || exists(fn_job + "run.job"))
        {
            selecttiltseriesjob.read(fn_job.c_str(), iscont, true);

            command += " --scale "
                       + selecttiltseriesjob.joboptions["scale"].getString();
            command += " --sigma_contrast "
                       + selecttiltseriesjob.joboptions["sigma_contrast"].getString();
            command += " --lowpass "
                       + selecttiltseriesjob.joboptions["lowpass"].getString();
            command += " --ctf_scale "
                       + selecttiltseriesjob.joboptions["ctf_scale"].getString();
            command += " --ctf_sigma_contrast "
                       + selecttiltseriesjob.joboptions["ctf_sigma_contrast"].getString();
            command += " --tomogram_lowpass "
                       + selecttiltseriesjob.joboptions["tomogram_lowpass"].getString();
            command += " --tomogram_scale "
                       + selecttiltseriesjob.joboptions["tomogram_scale"].getString();
            command += " --tomogram_sigma_contrast "
                       + selecttiltseriesjob.joboptions["tomogram_sigma_contrast"].getString();
        }
        else
        {
            command += " --scale 0.2";
            command += " --sigma_contrast 3";
            command += " --lowpass 20";
            command += " --ctf_scale 1";
            command += " --ctf_sigma_contrast 3";
            command += " --tomogram_scale 1";
            command += " --tomogram_sigma_contrast 3";
            command += " --tomogram_lowpass -1";
        }

        command += " &";
    }
	else if (pipeline.nodeList[mynode].type.find(LABEL_LOGFILE_CPIPE) != std::string::npos )
	{
		const char * default_pdf_viewer = getenv ("RELION_PDFVIEWER_EXECUTABLE");
		char mydefault[]=DEFAULTPDFVIEWER;
		if (default_pdf_viewer == NULL)
		{
			default_pdf_viewer=mydefault;
		}
		std::string myviewer(default_pdf_viewer);
		command = myviewer + " " + pipeline.nodeList[mynode].name + "&";
	}
	else if (pipeline.nodeList[mynode].type.find(LABEL_POLISH_PARAMS) != std::string::npos )
	{
		command = "cat " + pipeline.nodeList[mynode].name;
	}
	else
	{
		command = "relion_display --gui --i " + pipeline.nodeList[mynode].name + " &";
	}
	//std::cerr << " command= " << command << std::endl;
	int res= system(command.c_str());
}



void GuiMainWindow::cb_display(Fl_Widget* o, void* v)
{
	GuiMainWindow* T=(GuiMainWindow*)v;
	T->cb_display_i();
}

void GuiMainWindow::cb_display_i()
{
        std::string command = " relion_display --gui &" ;
        int res = system(command.c_str());
}

void GuiMainWindow::cb_toggle_continue_i()
{

	if (is_main_continue || do_overwrite_continue)
	{
		if (do_overwrite_continue)
		{
			if (current_job < 0 || current_job >= (int)pipeline.processList.size()) return;
			run_button->label("Overwrite!");
			run_button->color(NEON_BTN_OVERWRITE);
			if (pipeline.processList[current_job].alias != "None")
			{
				FileName fn_alias = pipeline.processList[current_job].alias;
				fn_alias = (fn_alias.afterFirstOf("/")).beforeLastOf("/");
				alias_current_job->value(fn_alias.c_str());
			}
			else
			{
				alias_current_job->value("Give_alias_here");
			}
			alias_current_job->position(0); //left-centered text in box
			alias_current_job->activate();
		}
		else
		{
			run_button->label("Continue!");
			run_button->color(NEON_BTN_CONTINUE);
			alias_current_job->deactivate();
		}
		run_button->labelcolor(NEON_FG_TEXT);
		run_button->labelfont(FL_HELVETICA_BOLD);
		run_button->labelsize(relion_neon::scaledFont(13));
	}
	else
	{
		run_button->label("Run!");
		run_button->color(GUI_RUNBUTTON_COLOR);
		run_button->labelcolor(NEON_FG_TEXT);
		run_button->labelfont(FL_HELVETICA_BOLD);
		run_button->labelsize(relion_neon::scaledFont(15));
		alias_current_job->activate();
	}

	int my_window = (browser->value() - 1);
	if (my_window >= 0 && my_window < nr_browse_tabs && gui_jobwindows[my_window] != NULL)
		gui_jobwindows[my_window]->toggle_new_continue(is_main_continue && !do_overwrite_continue);
}

void GuiMainWindow::cb_print_cl(Fl_Widget* o, void* v)
{
	GuiMainWindow* T=(GuiMainWindow*)v;
	T->cb_print_cl_i();
}

void GuiMainWindow::cb_print_cl_i()
{
	int iwin = browser->value() - 1;
	if (iwin < 0 || iwin >= nr_browse_tabs || gui_jobwindows[iwin] == NULL)
	{
		fl_message("Please select a job type from the left-hand list first.");
		return;
	}
	// And update the job inside it
	gui_jobwindows[iwin]->updateMyJob();

	if (use_ccpem_pipeliner)
	{
		std::string error_message;
		pipeline.PrintComCpipe(gui_jobwindows[iwin]->myjob, current_job, is_main_continue, false,
			DONT_MKDIR, commands, final_command, error_message);
	}

	else
	{
		std::string error_message;
		if (!pipeline.getCommandLineJob(gui_jobwindows[iwin]->myjob, current_job, is_main_continue, false,
				DONT_MKDIR, commands, final_command, error_message))
		{
			fl_message("%s",error_message.c_str());
		}
		else
		{
			std::string env_prefix;
			const std::map<std::string, std::string> &jev = gui_jobwindows[iwin]->myjob.job_env_vars;
			for (std::map<std::string, std::string>::const_iterator eit = jev.begin(); eit != jev.end(); ++eit)
			{
				std::string kclean, vclean;
				for (size_t ci = 0; ci < eit->first.size(); ci++)
				{
					unsigned char ch = (unsigned char)eit->first[ci];
					if ((ch >= 'A' && ch <= 'Z') || (ch >= 'a' && ch <= 'z') || (ch >= '0' && ch <= '9') || ch == '_')
						kclean.push_back((char)ch);
				}
				for (size_t ci = 0; ci < eit->second.size(); ci++)
				{
					unsigned char ch = (unsigned char)eit->second[ci];
					if ((ch >= 'A' && ch <= 'Z') || (ch >= 'a' && ch <= 'z') || (ch >= '0' && ch <= '9') ||
					    ch == '_' || ch == '.' || ch == '-' || ch == '/' || ch == ':' || ch == ',')
						vclean.push_back((char)ch);
				}
				if (!kclean.empty() && !vclean.empty())
				{
					if (env_prefix.empty())
						env_prefix = "env ";
					env_prefix += kclean + "=\"" + vclean + "\" ";
				}
			}
			std::string command= "", mesg = " The command is: ";
			for (int icom = 0; icom < (int)commands.size(); icom++)
			{
				if (icom > 0) command += " && ";
				command += env_prefix + commands[icom];
			}
			fl_input("%s", command.c_str(), mesg.c_str());
			// Don't free the returned string! It comes from Fl_Input::value(), which returns
			// "pointer to an internal buffer - do not free() this".
		}
	}
}

// Run button call-back functions
void GuiMainWindow::cb_run(Fl_Widget* o, void* v)
{
	GuiMainWindow* T=(GuiMainWindow*)v;
	if (use_ccpem_pipeliner)
	{
		T->cb_print_cl_i();
	}
	// Deactivate Run button to prevent the user from accidentally submitting many jobs
	run_button->deactivate();
	// Run the job
	T->cb_run_i(false, false); // 1st false means dont only_schedule, 2nd false means dont open the note editor window
}

// Run button call-back functions
void GuiMainWindow::cb_schedule(Fl_Widget* o, void* v)
{
	GuiMainWindow* T=(GuiMainWindow*)v;
	if (use_ccpem_pipeliner)
	{
		T->cb_print_cl_i();
	}
	T->cb_run_i(true, false); // 1st true means only_schedule, do not run, 2nd false means dont open the note editor window
}

void GuiMainWindow::cb_run_i(bool only_schedule, bool do_open_edit)
{
	long int my_overwrite_job_counter = pipeline.job_counter;
	if (do_overwrite_continue)
	{
		if (current_job < 0 || current_job >= (int)pipeline.processList.size())
		{
			do_overwrite_continue = false;
			cb_toggle_continue_i();
			run_button->activate();
			return;
		}
		std::string ask = "Are you sure you want to overwrite this job?";

		if (pipeline.checkDependency(current_job))
		{
			ask += "\nWARNING: This job's output nodes are used as inputs for other jobs,\nso overwriting this job may lead to inconsistent job history.";
		}

		int proceed =  fl_choice("%s", "Cancel", "Overwrite!", NULL, ask.c_str());
		if (!proceed)
		{
			do_overwrite_continue = false;
			cb_toggle_continue_i();
			run_button->activate();
			return;
		}
		else
		{
			long int overwrite_job_nr =  (pipeline.processList[current_job]).getJobNumber();
			cb_delete_i(false, false);
			pipeline.setJobCounter(overwrite_job_nr);
			// Make sure this is not a continue job anymore
			is_main_continue = false;
		}
	}

	// Get which jobtype the GUI is on now
	int iwin = browser->value() - 1;
	if (iwin < 0 || iwin >= nr_browse_tabs || gui_jobwindows[iwin] == NULL)
	{
		fl_message("Please select a job type from the left-hand list first.");
		run_button->activate();
		return;
	}
	// And update the job inside it
	gui_jobwindows[iwin]->updateMyJob();

	// Update timer
	tickTimeLastChanged();


	if (use_ccpem_pipeliner)
	{
		std::string error_message = "An error was encountered with the job parameters";
		if (!pipeline.runJobCpipe(gui_jobwindows[iwin]->myjob, current_job, only_schedule, is_main_continue, false, error_message))
		{
			// Still revert back to the correct job_counter for overwrite jobs!
			if (do_overwrite_continue) pipeline.setJobCounter(my_overwrite_job_counter);
			// Show the error
			fl_message("%s", error_message.c_str());
			// Allow the user to fix the error and submit this job again
			run_button->activate();
			return;
		}

	}
	else
	{
		std::string error_message;
		if (!pipeline.runJob(gui_jobwindows[iwin]->myjob, current_job, only_schedule, is_main_continue, false, error_message))
		{
			// Still revert back to the correct job_counter for overwrite jobs!
			if (do_overwrite_continue) pipeline.setJobCounter(my_overwrite_job_counter);
			// Show the error
			fl_message("%s", error_message.c_str());
			// Allow the user to fix the error and submit this job again
			run_button->activate();
			return;
		}
	}

	// If do_overwrite, revert to the correct job_counter
	if (do_overwrite_continue) pipeline.setJobCounter(my_overwrite_job_counter);

	// Update all job lists in the main GUI
	updateJobLists();

	// Open the edit note window
	if (do_open_edit)
	{
		// Open the note editor window
		cb_edit_note_i();
	}

	// Also set alias from the alias_current_job input
	if (!is_main_continue)
	{
		std::string alias= (std::string)alias_current_job->value();
		if (alias != "Give_alias_here" && alias != pipeline.processList[current_job].name)
			cb_set_alias_i(alias);
	}

	do_overwrite_continue = false;

	// Select this job now
	if (use_ccpem_pipeliner)
	{
		sleep(5); // make sure the pipeline has started running before updating
		cb_reread_pipeline_i();
		//loadJobFromPipeline(current_job);
	}
	else
	{
		loadJobFromPipeline(current_job);
	}

}


// Run button call-back functions
void GuiMainWindow::cb_delete(Fl_Widget* o, void* v)
{
	GuiMainWindow* T=(GuiMainWindow*)v;
	T->cb_delete_i();
}

void GuiMainWindow::cb_delete_i(bool do_ask, bool do_recursive)
{
	if (current_job < 0)
	{
		fl_message("Please select a job.");
		return;
	}

	std::vector<bool> deleteProcesses, deleteNodes;
	pipeline.deleteJobGetNodesAndProcesses(current_job, do_recursive, deleteNodes, deleteProcesses);

	// Before we do anything: confirm this is really what the user wants to do....
	int proceed;
	if (do_ask)
	{
		std::string ask;
		ask = "Are you sure you want to move the following processes to Trash? \n";
		for (size_t i = 0; i < deleteProcesses.size(); i++)
		{
			if (deleteProcesses[i])
			{
				std::string name = (pipeline.processList[i].alias == "None") ? pipeline.processList[i].name : pipeline.processList[i].alias;
				ask += " - " + name + "\n";
			}
		}
		proceed =  fl_choice("%s", "Cancel", "Move", NULL, ask.c_str());
	}
	else
	{
		proceed = 1;
	}

	if (proceed)
	{

		if (use_ccpem_pipeliner)
		{
			std::string thejob = pipeline.processList[current_job].name;
			std::string command = "reSPYon --delete_job " + thejob;
			int res = system(command.c_str());

			// Reset current_job
			current_job = -1;
			fillStdOutAndErr();

			// Update all job lists in the main GUI
			cb_reread_pipeline_i();
		}
		else
		{
			pipeline.deleteNodesAndProcesses(deleteNodes, deleteProcesses);
		}

		// Reset current_job
		current_job = -1;
		fillStdOutAndErr();

		// Update all job lists in the main GUI
		updateJobLists();
	}
}

// Run button call-back functions
void GuiMainWindow::cb_gently_clean_all_jobs(Fl_Widget* o, void* v)
{
	GuiMainWindow* T=(GuiMainWindow*)v;
	T->cb_clean_all_jobs_i(false);
}

// Run button call-back functions
void GuiMainWindow::cb_harshly_clean_all_jobs(Fl_Widget* o, void* v)
{
	GuiMainWindow* T=(GuiMainWindow*)v;
	T->cb_clean_all_jobs_i(true);
}

void GuiMainWindow::cb_clean_all_jobs_i(bool do_harsh)
{
	int proceed = 1;
	std::string ask;
	if (do_harsh)
	{
		ask = "Are you sure you want to harshly clean up intermediate files from the entire pipeline? \n\n\
Harsh cleaning will remove micrographs, movies and particle stacks from all MotionCorr, Extract, \n\
Polish and Subtract directories. This means you will NOT be able to use those images in subsequent runs anymore, \n\
although you could always recreate the data by continuing the job (possibly at considerable computing costs).\n \n \
You can protect specific jobs from harsh cleaning by creating a file called \"NO_HARSH_CLEAN\" inside their directory,\n\
e.g. by using \"touch Polish/job045/NO_HARSH_CLEAN\". Below is a list of currently protected jobs (if any):\n \n";

		for (int myjob = 0; myjob < pipeline.processList.size(); myjob++)
		{
			if (pipeline.processList[myjob].status == PROC_FINISHED_SUCCESS &&
			    (pipeline.processList[myjob].type == PROC_MOTIONCORR ||
			     pipeline.processList[myjob].type == PROC_EXTRACT ||
			     pipeline.processList[myjob].type == PROC_SUBTRACT))
			{
				if (exists(pipeline.processList[myjob].name + "NO_HARSH_CLEAN"))
					ask += pipeline.processList[myjob].name + " \n";
			}
		}
	}
	else
	{
		ask = "Are you sure you want to gently clean up intermediate files from the entire pipeline?";
	}

	proceed = fl_choice("%s", "Cancel", "Clean up", NULL, ask.c_str());
	if (proceed)
	{
		std::string how = (do_harsh) ? "Harshly" : "Gently";
		std::cout << how << " cleaning all finished jobs ..." << std::endl;

		if (use_ccpem_pipeliner)
		{
			std::string isharsh = (do_harsh) ? "--harsh" : "";
			std::string command  = "reSPYon --cleanup ALL " + isharsh;
			int res = system(command.c_str());
		}
		else
		{
			std::string error_message;
			if (!pipeline.cleanupAllJobs(do_harsh, error_message))
				fl_message("%s",error_message.c_str());
		}

		fl_message("Done cleaning! Don't forget the files are all still in the Trash folder. Use the \"Empty Trash\" option from the File menu to permanently delete them.");
	}
}

// Run button call-back functions
void GuiMainWindow::cb_gentle_cleanup(Fl_Widget* o, void* v)
{
	GuiMainWindow* T=(GuiMainWindow*)v;
	T->cb_cleanup_i(-1, true, false);
}

void GuiMainWindow::cb_harsh_cleanup(Fl_Widget* o, void* v)
{
	GuiMainWindow* T=(GuiMainWindow*)v;
	T->cb_cleanup_i(-1, true, true);
}

void GuiMainWindow::cb_cleanup_i(int myjob, bool do_verb, bool do_harsh)
{
	// Allow cleaning the currently selected job from the GUI
	if (myjob < 0)
	{
		if (current_job < 0 || current_job >= (int)pipeline.processList.size())
		{
			fl_message("Please select a job.");
			return;
		}
		myjob = current_job;
	}
	if (myjob < 0 || myjob >= (int)pipeline.processList.size())
		return;

	int proceed = 1;
	if (do_verb)
	{
		std::string ask;
		ask = "Are you sure you want to clean up intermediate files from " + pipeline.processList[myjob].name + "?";
		proceed = fl_choice("%s", "Cancel", "Clean up", NULL, ask.c_str());
	}

	if (proceed)
	{
		if (use_ccpem_pipeliner)
		{
			std::string isharsh = (do_harsh) ? "--harsh" : "";
			std::string jobname  = pipeline.processList[myjob].name;
			std::string command  = "reSPYon --cleanup " + jobname + " " + isharsh;
			int res = system(command.c_str());
		}
		else
		{
			std::string error_message;
			if (!pipeline.cleanupJob(myjob, do_harsh, error_message))
				fl_message("%s",error_message.c_str());
		}
	}
}

// Run button call-back functions
void GuiMainWindow::cb_set_alias(Fl_Widget* o, void* v)
{
	GuiMainWindow* T=(GuiMainWindow*)v;
	T->cb_set_alias_i();
}

void GuiMainWindow::cb_set_alias_i(std::string alias)
{
	if (current_job < 0 || current_job >= (int)pipeline.processList.size())
	{
		fl_message("Please select a job.");
		return;
	}

	FileName fn_pre, fn_jobnr, fn_post, fn_dummy, default_ask;
	if (!decomposePipelineFileName(pipeline.processList[current_job].name, fn_pre, fn_jobnr, fn_post))
		REPORT_ERROR("GuiMainWindow::cb_set_alias_i ERROR: invalid pipeline process name: " + pipeline.processList[current_job].name);

	// Start the asking window with the current alias
	std::string error_message;
	FileName fn_alias = pipeline.processList[current_job].alias;
	if (fn_alias != "None")
	{
		default_ask = fn_alias.without(fn_pre);
		if (default_ask[default_ask.length()-1] == '/')
			default_ask = default_ask.beforeLastOf("/");
	}
	else
		default_ask = fn_jobnr.beforeLastOf("/");

	bool is_done = false;
	while (!is_done)
	{
		// If the alias already contains a uniquedate string it may be a continuation of a relion_refine job
		// (where alias_current_job contains a different uniqdate than the outputname of the job)
		if (alias == "" || decomposePipelineFileName(alias, fn_dummy, fn_dummy, fn_dummy) ) // if an alias is provided, just check it is unique, otherwise ask
		{
			const char * palias;
			palias =  fl_input("Rename to: ", default_ask.c_str());
			if (palias == NULL)
				return;
			std::string al2(palias);
			alias = al2;
		}

		if (use_ccpem_pipeliner)
		{
			std::string jobname  = pipeline.processList[current_job].name;
			std::string command  = "reSPYon --set_alias " + jobname + " " + alias;
			int res = system(command.c_str());
			is_done = true;
			cb_reread_pipeline_i();

		}
		else
		{
			if (pipeline.setAliasJob(current_job, alias, error_message))
				is_done = true;
			else
			{
				alias = "";
				fl_message("%s",error_message.c_str());
			}
		}
	}
}

// Run button call-back functions
void GuiMainWindow::cb_abort(Fl_Widget* o, void* v)
{
	GuiMainWindow* T=(GuiMainWindow*)v;
	T->cb_abort_i();
}

void GuiMainWindow::cb_abort_i(std::string alias)
{
	if (current_job < 0 || current_job >= (int)pipeline.processList.size())
	{
		fl_message("Please select a job.");
		return;
	}

	if (pipeline.processList[current_job].status != PROC_RUNNING)
	{
		std::string error_message = "You can only abort running jobs ... ";
		fl_message("%s",error_message.c_str());
	}
	else
	{
		std::string ask = "Are you sure you want to abort job: " + pipeline.processList[current_job].name + " ?";
		int proceed =  fl_choice("%s", "Cancel", "Abort!", NULL, ask.c_str());
		if (proceed)
		{
			if (use_ccpem_pipeliner)
			{
					std::string jobname = pipeline.processList[current_job].name;
					std::string command = "reSPYon --set_status " + jobname + " aborted";
					int res = system(command.c_str());
					cb_reread_pipeline_i();
			}
			else
			{
				touch(pipeline.processList[current_job].name + RELION_JOB_ABORT_NOW);
			}
		}

	}
}

// Run button call-back functions
void GuiMainWindow::cb_mark_as_finished(Fl_Widget* o, void* v)
{
	GuiMainWindow* T=(GuiMainWindow*)v;
	T->cb_mark_as_finished_i();
}

// Run button call-back functions
void GuiMainWindow::cb_mark_as_failed(Fl_Widget* o, void* v)
{
	GuiMainWindow* T=(GuiMainWindow*)v;
	T->cb_mark_as_finished_i(true);
}

void GuiMainWindow::cb_mark_as_finished_i(bool is_failed)
{
	if (current_job < 0 || current_job >= (int)pipeline.processList.size())
	{
		fl_message("You can only mark existing jobs as finished!");
		return;
	}

	if (use_ccpem_pipeliner)
	{
		if (is_failed)
		{
			std::string jobname = pipeline.processList[current_job].name;
			std::string command = "reSPYon --set_status " + jobname + " failed";
			int res = system(command.c_str());
		}

		else
		{
			std::string jobname = pipeline.processList[current_job].name;
			std::string command = "reSPYon --set_status " + jobname + " finished";
			int res = system(command.c_str());
		}
		cb_reread_pipeline_i();
	}
	else
	{
		std::string error_message;
		if (!pipeline.markAsFinishedJob(current_job, error_message, is_failed))
			fl_message("%s",error_message.c_str());
		else
			updateJobLists();
	}
}

void GuiMainWindow::cb_edit_note(Fl_Widget*, void* v)
{
	GuiMainWindow* T=(GuiMainWindow*)v;
	T->cb_edit_note_i();
}

void GuiMainWindow::cb_edit_project_note(Fl_Widget*, void* v)
{
  	GuiMainWindow* T=(GuiMainWindow*)v;
	T->cb_edit_note_i(true); // true means is_project_note
}

void GuiMainWindow::cb_edit_note_i(bool is_project_note)
{
	FileName fn_note;
	std::string title;
	if (is_project_note)
	{
		fn_note = "project_note.txt";
		title = "Overall project notes";
	}
	else
	{
		if (current_job < 0 || current_job >= (int)pipeline.processList.size())
		{
			fl_message(" You can only edit the note for existing jobs ... ");
			return;
		}
		fn_note = pipeline.processList[current_job].name + "note.txt";
		title = (pipeline.processList[current_job].alias == "None") ? pipeline.processList[current_job].name : pipeline.processList[current_job].alias;
	}
	int nw = relion_neon::scaled(680);
	int nh = relion_neon::scaled(420);
	relion_neon::clampWindowToWorkArea(nw, nh);
	NoteEditorWindow* w = new NoteEditorWindow(nw, nh, title.c_str(), fn_note, !maingui_do_read_only);
	w->show();
}

// Save button call-back function
void GuiMainWindow::cb_save(Fl_Widget* o, void* v)
{
	GuiMainWindow* T=(GuiMainWindow*)v;
	T->cb_save_i();
}

void GuiMainWindow::cb_save_i()
{
	// Get which job we're dealing with, and update it from the GUI
	int iwin = browser->value() - 1;
	if (iwin < 0 || iwin >= nr_browse_tabs || gui_jobwindows[iwin] == NULL)
	{
		fl_message("Please select a job type from the left-hand list first.");
		return;
	}
	gui_jobwindows[iwin]->updateMyJob();

	// SHWS 16092021: to prevent empty labels when saving a job.star from the GUI, go through getCommandLineJob, which also sets deeper levels of labels
	std::string error_message;
    std::string _final_command;
    std::vector<std::string> _commands;
	if (!pipeline.getCommandLineJob(gui_jobwindows[iwin]->myjob, current_job, is_main_continue, false,
			DONT_MKDIR, _commands, _final_command, error_message))
	{
		fl_message("%s",error_message.c_str());
	}
	else
	{

		Fl_File_Chooser chooser(".", "job.star", Fl_File_Chooser::DIRECTORY, "Choose directory to save job.star file");
		chooser.color(GUI_BACKGROUND_COLOR);
		chooser.textsize(relion_neon::scaledFont(13));
		chooser.show();
		while(chooser.shown()) Fl::wait();
		if ( chooser.value() == NULL ) return;

		char relname[FL_PATH_MAX];
		fl_filename_relative(relname,sizeof(relname),chooser.value());
		FileName fn_dir = (std::string)relname;
		if (fn_dir == "") fn_dir = ".";
		gui_jobwindows[iwin]->myjob.write(fn_dir + "/job.star");

		// Also save hidden job.star file
		gui_jobwindows[iwin]->myjob.write("");
	}

}

// Load button call-back function
void GuiMainWindow::cb_load(Fl_Widget* o, void* v)
{
	GuiMainWindow* T=(GuiMainWindow*)v;
	T->cb_load_i();
}

void GuiMainWindow::cb_load_i()
{
	Fl_File_Chooser chooser(".", "job.star", Fl_File_Chooser::SINGLE, "Choose job.star file");
	chooser.color(GUI_BACKGROUND_COLOR);
	chooser.textsize(relion_neon::scaledFont(13));
	chooser.show();
	while(chooser.shown()) Fl::wait();
	if ( chooser.value() == NULL ) return;

	char relname[FL_PATH_MAX];
	fl_filename_relative(relname,sizeof(relname),chooser.value());
	FileName fn_job = relname;
	RelionJob thisjob;
	bool loaded_is_continue = false;
	if (thisjob.read(fn_job, loaded_is_continue, true)) // true means initialise
	{
		// Match job type AND SPA/Tomo mode for dual-mode jobs (tomography-only PROC_TOMO_* windows
		// are always constructed with is_tomo=false but their CLI/pipeliner job.star may set _rlnJobIsTomo 1).
		auto isDualModeJob = [](int jtype) {
			return jtype == PROC_MOTIONCORR || jtype == PROC_CTFFIND ||
			       jtype == PROC_INIMODEL   || jtype == PROC_3DCLASS ||
			       jtype == PROC_3DAUTO     || jtype == PROC_POST;
		};
		int matched_tab = -1;
		for (int t = 0; t < nr_browse_tabs; t++)
		{
			if (gui_jobwindows[t] != NULL &&
			    gui_jobwindows[t]->myjob.type == thisjob.type &&
			    (!isDualModeJob(thisjob.type) || gui_jobwindows[t]->is_tomo == thisjob.is_tomo))
			{
				matched_tab = t;
				break;
			}
		}
		if (matched_tab < 0)
		{
			fl_message("Warning: loaded job (%s) is not available in this GUI mode (SPA vs Tomo), ignoring load request ...",
			           thisjob.is_tomo ? "Tomography" : "Single-Particle");
			return;
		}
		current_job = -1;
		browser->value(matched_tab + 1);
		cb_select_browsegroup_i();
		// A job.star loaded via File -> Load is a template for a new job (current_job == -1),
		// never an existing pipeline entry; keep continue mode OFF so PipeLine::runJob() never
		// indexes processList[-1].
		thisjob.is_continue = false;
		gui_jobwindows[matched_tab]->myjob = thisjob;
		gui_jobwindows[matched_tab]->updateMyGui();

		is_main_continue = false;
		do_overwrite_continue = false;
		cb_toggle_continue_i();
	}
	else
	{
		fl_message("Warning: unrecognised job type, ignoring load request ...");
	}
}

// Load button call-back function
void GuiMainWindow::cb_undelete_job(Fl_Widget* o, void* v)
{
	GuiMainWindow* T=(GuiMainWindow*)v;
	T->cb_undelete_job_i();
}

void GuiMainWindow::cb_undelete_job_i()
{
	std::string fn_dir = "./Trash/.";
	std::string fn_filter = "Pipeline STAR files (job_pipeline.star)";
	Fl_File_Chooser chooser(fn_dir.c_str(),  fn_filter.c_str(), Fl_File_Chooser::SINGLE, "Choose pipeline STAR file to import");
	chooser.color(GUI_BACKGROUND_COLOR);
	chooser.textsize(relion_neon::scaledFont(13));
	chooser.show();
	// Block until user picks something.
	while(chooser.shown())
		{ Fl::wait(); }

	// User hit cancel?
	if ( chooser.value() == NULL )
		return;

	char relname[FL_PATH_MAX];
	fl_filename_relative(relname,sizeof(relname),chooser.value());
	FileName fn_pipe(relname);

	if (use_ccpem_pipeliner)
	{
		// needed an adaptor to get the job name from the pipeline file that was selected
		size_t splitit;
		std::string trashfile = relname;
		splitit=trashfile.find_last_of("/\\");
		std::string trashdir = trashfile.substr(0,splitit);
		splitit = trashdir.find_first_of("/\\");
		std::string projdir = trashdir.substr(splitit+1);
		std::string undelcom = "reSPYon --undelete_job " + projdir;
		int res = system(undelcom.c_str());
		cb_reread_pipeline_i();
	}
	else
	{
		pipeline.undeleteJob(fn_pipe);
	}
}

// Re-order running and finished job lists
void GuiMainWindow::cb_order_jobs_alphabetically(Fl_Widget* o, void* v)
{
	GuiMainWindow* T=(GuiMainWindow*)v;
	do_order_alphabetically = true;
	T->fillRunningJobLists();
	}

// Re-order running and finished job lists
void GuiMainWindow::cb_order_jobs_chronologically(Fl_Widget* o, void* v)
{
	GuiMainWindow* T=(GuiMainWindow*)v;
	do_order_alphabetically = false;
	T->fillRunningJobLists();
}

// Empty-trash button call-back function
void GuiMainWindow::cb_empty_trash(Fl_Widget* o, void* v)
{
	GuiMainWindow* T=(GuiMainWindow*)v;
	T->cb_empty_trash_i();
}

void GuiMainWindow::cb_empty_trash_i()
{
	std::string ask = "Are you sure you want to remove the entire Trash folder?";
	int proceed =  fl_choice("%s", "Cancel", "Empty Trash", NULL, ask.c_str());
	if (proceed)
	if (use_ccpem_pipeliner)
	{
		std::string command = "reSPYon --empty_trash";
		int res = system(command.c_str());
	}
	else
	{
		std::string command = "rm -rf Trash";
		std::cout << " Executing: " << command << std::endl;
		int res = system(command.c_str());
	}

}

void GuiMainWindow::cb_print_notes(Fl_Widget*, void* v)
{
  	 GuiMainWindow* T=(GuiMainWindow*)v;
	T->cb_print_notes_i();
}

void GuiMainWindow::cb_print_notes_i()
{
	std::ofstream  fh;
	FileName fn_tmp = pipeline.name + "_all_notes.txt";
	fh.open((fn_tmp).c_str(), std::ios::out);

	for (size_t i = 0; i < pipeline.processList.size(); i++)
	{
		FileName fn_note = pipeline.processList[i].name+"note.txt";
		fh << " ################################################################ " << std::endl;
		fh << " # Job= " << pipeline.processList[i].name;
		if (pipeline.processList[i].alias != "None")
			fh <<" alias: " << pipeline.processList[i].alias;
		fh	<< std::endl;
		if (exists(fn_note))
		{
			std::ifstream in(fn_note.data(), std::ios_base::in);
			std::string line;
			if (in.fail())
				REPORT_ERROR( (std::string) "ERROR: cannot read file " + fn_note);
    	    in.seekg(0);
    	    while (getline(in, line, '\n'))
    	    {
    	    	fh << line << std::endl;
    	    }
			in.close();
		}
	}
	fh.close();

	fl_message("Done writing all notes into file: %s" , fn_tmp.c_str());
}

void GuiMainWindow::cb_remake_nodesdir(Fl_Widget*, void* v)
{
	GuiMainWindow* T=(GuiMainWindow*)v;
	T->cb_remake_nodesdir_i();
}

void GuiMainWindow::cb_remake_nodesdir_i()
{
	pipeline.remakeNodeDirectory();
}

void GuiMainWindow::cb_reread_pipeline(Fl_Widget*, void* v)
{
	GuiMainWindow* T=(GuiMainWindow*)v;
	T->cb_reread_pipeline_i();
}

void GuiMainWindow::cb_reread_pipeline_i()
{
	std::string lock_message = " mainGUI reread_pipeline_i";
	pipeline.read(DO_LOCK, lock_message);
	// With the locking system, each read needs to be followed soon with a write
	pipeline.write(DO_LOCK);
	if (current_job >= (int)pipeline.processList.size())
		current_job = -1;
	updateJobLists();
	stdout_cache.invalidate();
	stderr_cache.invalidate();
	fillStdOutAndErr();
}


void GuiMainWindow::cb_reactivate_runbutton(Fl_Widget* o, void* v)
{
	GuiMainWindow* T=(GuiMainWindow*)v;
	T->cb_reactivate_runbutton_i();
}

void GuiMainWindow::cb_reactivate_runbutton_i()
{
	run_button->activate();
}

void GuiMainWindow::cb_toggle_overwrite_continue(Fl_Widget* o, void* v)
{
	GuiMainWindow* T=(GuiMainWindow*)v;
	T->cb_toggle_overwrite_continue_i();
}

void GuiMainWindow::cb_toggle_overwrite_continue_i()
{
	do_overwrite_continue = !do_overwrite_continue;
	cb_toggle_continue_i();
}

void GuiMainWindow::cb_show_initial_screen(Fl_Widget* o, void* v)
{
	GuiMainWindow* T=(GuiMainWindow*)v;
	T->cb_show_initial_screen_i();
}

void GuiMainWindow::cb_show_initial_screen_i()
{
	run_button->deactivate();
	cb_select_browsegroup_i(true);
}

void GuiMainWindow::cb_start_pipeliner(Fl_Widget* o, void* v)
{
	GuiMainWindow* T=(GuiMainWindow*)v;
	T->cb_start_pipeliner_i();
}

void GuiMainWindow::cb_start_pipeliner_i()
{
	std::vector<FileName> job_names;

	for (long int ii =0; ii < scheduled_processes.size(); ii++)
	{
		long int id = scheduled_processes[ii];
		job_names.push_back(pipeline.processList[id].name);
	}
	int sw = relion_neon::scaled(460);
	int sh = relion_neon::scaled(360);
	relion_neon::clampWindowToWorkArea(sw, sh);
	SchedulerWindow* w = new SchedulerWindow(sw, sh, "RELION-5 Neon - Select jobs to execute");
	w->fill(pipeline.name, job_names);
}

void GuiMainWindow::cb_stop_pipeliner(Fl_Widget* o, void* v)
{
	GuiMainWindow* T=(GuiMainWindow*)v;
	T->cb_stop_pipeliner_i();
}

void GuiMainWindow::cb_stop_pipeliner_i()
{
	std::string fn_filter = "Pipeline scheduled file (RUNNING_PIPELINER_" + pipeline.name + "_*)";
	Fl_File_Chooser chooser(".",  fn_filter.c_str(), Fl_File_Chooser::SINGLE, "Choose which scheduler to stop");
	chooser.color(GUI_BACKGROUND_COLOR);
	chooser.textsize(relion_neon::scaledFont(13));
	chooser.show();
	// Block until user picks something.
	while(chooser.shown())
		{ Fl::wait(); }

	// User hit cancel?
	if ( chooser.value() == NULL )
		return;

	FileName fn_del(chooser.value());
	std::cout <<" Deleting file : " << fn_del<< std::endl;
	std::remove(fn_del.c_str());
}

void GuiMainWindow::cb_toggle_expand_stdout(Fl_Widget* o, void* v)
{
	GuiMainWindow* T=(GuiMainWindow*)v;
	T->cb_toggle_expand_stdout_i();
}

void GuiMainWindow::cb_toggle_expand_stdout_i()
{
	if (show_expand_stdout)
	{
		expand_stdout_grp->hide();
		pipeliner_jobs_grp->show();
		expand_stdout_button->label("I/O view");
		show_expand_stdout = false;
	}
	else
	{
		expand_stdout_grp->show();
		pipeliner_jobs_grp->hide();
		expand_stdout_button->label("Job view");
		show_expand_stdout = true;
	}
}

void GuiMainWindow::cb_about(Fl_Widget* o, void* v)
{
	GuiMainWindow* T=(GuiMainWindow*)v;
	T->cb_about_i();
}

void GuiMainWindow::cb_about_i()
{
#define HELPTEXT ("RELION-5 Neon (based on RELION " RELION_SHORT_VERSION ")\n\n\
RELION-5 Neon adds GPU/NAS performance optimizations and a dark, scalable, SSH-X11-friendly interface \
while preserving 100% file and project compatibility with standard RELION 5.\n\n\
RELION is mainly developed in the group of Sjors Scheres at the MRC Laboratory of Molecular Biology. They are grateful for contributions by other labs and companies. \n\
\
Note that RELION is completely free, open-source software. You can redistribute it and/or modify it for your own purposes, but please do make sure \
the contribution of the developers are acknowledged appropriately. In order to maintain an overview of existing versions, a notification regarding  \
any redistribution of (modified versions of) the code is appreciated (contact Sjors directly).\n\n\
If RELION is useful in your work, please cite us. Relevant papers are:\n \n \
 * General Bayesian approach (and first mention of RELION):\n\
     Scheres (2012) J. Mol. Biol. (PMID: 22100448)\n\n\
 * RELION implementation details and the 3D auto-refine procedure:\n\
     Scheres (2012) J. Struct. Biol. (PMID: 23000701)\n\n\
 * Gold-standard FSC and the relevance of the 0.143 criterion:\n\
     Scheres & Chen (2012) Nat. Meth. (PMID: 22842542)\n\n\
 * Correction of mask effects on the FSC curve by randomised phases:\n\
     Chen et al. (2013) Ultramicroscopy (PMID: 23872039)\n\n\
 * Auto-picking :\n\
     Scheres (2014) J. Struct. Biol. (PMID: 25486611)\n\n\
 * Sub-tomogram averaging :\n\
     Bharat et al. (2015) Structure (PMID: 26256537)\n\n\
 * RELION 2.0 GPU capability and autopicking acceleration:\n\
     Kimanius et al. (2016) eLife (PMID: 27845625)\n\n\
 * Helical reconstruction:\n\
     He & Scheres (2017) J, Struct. Biol. (PMID: 28193500)\n\n\
 * RELION 3.0 CTFRefine, RelionIt, CPU acceleration, Ewald sphere correction:\n\
     Zivanov et al. (2018) eLife (PMID: 30412051)\n\n\
 * Multibody refinement:\n\
     Nakane et al. (2018) eLife (PMID: 29856314)\n\n\
 * Bayesian Polishing:\n\
     Zivanov et al. (2019) IUCrJ (PMID: 30713699)\n\n\
 * Higher-order aberration correction, magnification anisotropy correction\n\
     Zivanov et al. (2020) IUCrJ (PMID: 32148853)\n\n\
 * Amyloid structure determination:\n\
     Scheres (2020) Acta Cryst. D (PMID: 32038040)\n\n\
 * Blush regularization:\n\
     Kimanius et al. (2023) preprint (DOI: 10.1101/2023.10.23.563586)\n\n\
 * ModelAngelo:\n\
     Jamali et al. (2023) preprint (DOI: 10.1101/2023.05.16.541002)\n\n\
 * DynaMight:\n\
     Schwab et al. (2023) preprint (DOI: 10.1101/2023.10.18.562877)\n\n\
\
Please also cite relevant papers when you used external programs or their algorithms re-implemented in RELION: \n \n \
* MOTIONCOR2 algorithm for beam-induced motion correction:\n\
    Zheng et al (2017) Nat. Meth. (PMID: 28250466)\n\n\
* CTFFIND4 for CTF-estimation:\n\
    Rohou & Grigorieff (2015) J. Struct. Biol. (PMID: 26278980)\n\n\
* GCTF for CTF-estimation:\n\
    Zhang (2016) J. Struct. Biol. (PMID: 26592709)\n\n\
* ResMap for local-resolution estimation:\n\
    Kucukelbir et al. (2014) Nat. Meth. (PMID: 24213166)\n\n\
* Symmetry relaxation:\n\
    Ilca et al. (2019) Nature (PMID: 31142835) \n\
    Abrishami et al. (2020) Prog. Biophys. Mol. Biol. (PMID: 32470354) \n\n\
* Topaz auto-picking:\n\
    Bepler et al. (2019) Nature Methods (PMID: 31591578) \n\
* Postscript plots are made using CPlot2D from http://www.amzsaki.com\n\n\
\
About RELION-5 Neon:\n\n\
The RELION-5 Neon startup panel is rendered with lightweight vector graphics for instant, \
flicker-free display over SSH X11 forwarding and XQuartz, while preserving full project \
compatibility with upstream RELION 5.\
")

	ShowHelpText help(HELPTEXT);
}

void GuiMainWindow::cb_window_close(Fl_Widget*, void* v)
{
	// Never let pressing Escape accidentally close the entire RELION GUI!
	if (Fl::event() == FL_SHORTCUT && Fl::event_key() == FL_Escape)
		return;
	GuiMainWindow *T = (GuiMainWindow*)v;
	T->cb_quit_i();
}

void GuiMainWindow::cb_splitter_drag(int new_y, void *userdata)
{
	GuiMainWindow *T = (GuiMainWindow*)userdata;
	if (T == NULL || pipeliner_jobs_grp == NULL)
		return;
	int content_y = pipeliner_jobs_grp->y();
	int content_h = pipeliner_jobs_grp->h();
	if (content_h <= 0)
		return;
	double r = (double)(new_y - content_y) / (double)content_h;
	if (r < 0.25) r = 0.25;
	if (r > 0.80) r = 0.80;
	T->splitter_ratio = r;
	T->layoutWidgets(T->w(), T->h());
	T->redraw();
}

void GuiMainWindow::cb_finished_filter(Fl_Widget*, void* v)
{
	GuiMainWindow *T = (GuiMainWindow*)v;
	if (T != NULL)
		T->fillRunningJobLists();
}

bool GuiMainWindow::getActiveRefineJobWindow(int &out_iwin, const char *action_name)
{
	if (is_showing_initial_screen)
	{
		fl_message("%s:\nPlease select a 3D auto-refine, 3D classification, 2D classification, 3D initial model, or 3D multi-body job first.", action_name);
		return false;
	}
	int iwin = browser->value() - 1;
	if (iwin < 0 || iwin >= nr_browse_tabs || gui_jobwindows[iwin] == NULL)
		return false;
	int jtype = gui_jobwindows[iwin]->myjob.type;
	bool is_refine_job = (jtype == PROC_3DAUTO || jtype == PROC_3DCLASS ||
	                      jtype == PROC_2DCLASS || jtype == PROC_INIMODEL ||
	                      jtype == PROC_MULTIBODY);
	if (!is_refine_job || gui_jobwindows[iwin]->guientries.find("other_args") == gui_jobwindows[iwin]->guientries.end())
	{
		fl_message("%s applies only to relion_refine-based jobs (3D auto-refine, 3D classification, 2D classification, 3D initial model, or 3D multi-body).", action_name);
		return false;
	}
	out_iwin = iwin;
	return true;
}

void GuiMainWindow::cb_neon_toggle_blush_daemon(Fl_Widget*, void* v)
{
	GuiMainWindow *T = (GuiMainWindow*)v;
	if (relion_neon::envFlagIsTrue("RELION_BLUSH_NO_DAEMON"))
		unsetenv("RELION_BLUSH_NO_DAEMON");
	else
		setenv("RELION_BLUSH_NO_DAEMON", "1", 1);
	T->syncNeonMenuState();
}

void GuiMainWindow::cb_neon_toggle_blush_keep_files(Fl_Widget*, void* v)
{
	GuiMainWindow *T = (GuiMainWindow*)v;
	if (relion_neon::envFlagIsTrue("RELION_BLUSH_KEEP_FILES"))
		unsetenv("RELION_BLUSH_KEEP_FILES");
	else
		setenv("RELION_BLUSH_KEEP_FILES", "1", 1);
	T->syncNeonMenuState();
}

void GuiMainWindow::cb_neon_toggle_blush_compile(Fl_Widget*, void* v)
{
	GuiMainWindow *T = (GuiMainWindow*)v;
	if (relion_neon::envFlagIsTrue("RELION_BLUSH_COMPILE"))
		unsetenv("RELION_BLUSH_COMPILE");
	else
		setenv("RELION_BLUSH_COMPILE", "1", 1);
	T->syncNeonMenuState();
}

void GuiMainWindow::cb_neon_set_blush_precision(Fl_Widget*, void* v)
{
	GuiMainWindow *T = (GuiMainWindow*)v;
	if (T == NULL || T->menubar == NULL || T->menubar->mvalue() == NULL || T->menubar->mvalue()->label() == NULL)
		return;
	std::string lbl(T->menubar->mvalue()->label());
	if (lbl.find("Auto") != std::string::npos)
		setenv("RELION_BLUSH_PRECISION", "auto", 1);
	else if (lbl.find("BF16") != std::string::npos)
		setenv("RELION_BLUSH_PRECISION", "bf16", 1);
	else if (lbl.find("FP16") != std::string::npos)
		setenv("RELION_BLUSH_PRECISION", "fp16", 1);
	else
		unsetenv("RELION_BLUSH_PRECISION");
	T->syncNeonMenuState();
}

void GuiMainWindow::cb_neon_set_blush_batch(Fl_Widget*, void* v)
{
	GuiMainWindow *T = (GuiMainWindow*)v;
	const char *cur = getenv("RELION_BLUSH_BATCH_SIZE");
	const char *ans = fl_input("Blush GPU mini-batch size (leave empty for default):", cur ? cur : "");
	if (ans == NULL)
		return;
	std::string s(ans);
	size_t first = s.find_first_not_of(" \t");
	if (first == std::string::npos)
		s.clear();
	else
		s = s.substr(first, s.find_last_not_of(" \t") - first + 1);
	if (s.empty() || s == "default")
	{
		unsetenv("RELION_BLUSH_BATCH_SIZE");
	}
	else
	{
		char *endp = NULL;
		errno = 0;
		long val = std::strtol(s.c_str(), &endp, 10);
		if (errno != 0 || endp == s.c_str() || *endp != '\0' || val <= 0 || val > 256)
		{
			fl_message("Please enter a positive integer between 1 and 256 (or leave empty for default).");
			return;
		}
		setenv("RELION_BLUSH_BATCH_SIZE", std::to_string(val).c_str(), 1);
	}
	T->syncNeonMenuState();
}

void GuiMainWindow::cb_neon_set_free_gpu_mem(Fl_Widget*, void* v)
{
	GuiMainWindow *T = (GuiMainWindow*)v;
	int iwin = -1;
	if (!T->getActiveRefineJobWindow(iwin, "Set --free_gpu_memory"))
		return;
	GuiEntry &ent = gui_jobwindows[iwin]->guientries["other_args"];
	std::string cur_args = ent.inp ? std::string(ent.inp->value()) : std::string("");
	std::string cur_val = relion_neon::getFlagValueToken(cur_args, "--free_gpu_memory");
	const char *ans = fl_input("Minimum free GPU memory to leave unallocated in MB (--free_gpu_memory).\nLeave empty to remove the flag (default):", cur_val.c_str());
	if (ans == NULL)
		return;
	std::string s(ans);
	size_t first = s.find_first_not_of(" \t");
	if (first == std::string::npos)
		s.clear();
	else
		s = s.substr(first, s.find_last_not_of(" \t") - first + 1);
	if (!s.empty())
	{
		char *endp = NULL;
		errno = 0;
		long val = std::strtol(s.c_str(), &endp, 10);
		if (errno != 0 || endp == s.c_str() || *endp != '\0' || val < 0 || val > 65536)
		{
			fl_message("Please enter a valid integer number of MB between 0 and 65536 (e.g. 2000), or leave empty to clear.");
			return;
		}
		s = std::to_string(val);
	}
	std::string updated = relion_neon::setFlagValueToken(cur_args, "--free_gpu_memory", s);
	ent.setValue(updated);
	gui_jobwindows[iwin]->myjob.joboptions["other_args"].value = updated;
}

void GuiMainWindow::cb_neon_toggle_keep_scratch(Fl_Widget*, void* v)
{
	GuiMainWindow *T = (GuiMainWindow*)v;
	int iwin = -1;
	if (!T->getActiveRefineJobWindow(iwin, "Toggle --keep_scratch"))
		return;
	GuiEntry &ent = gui_jobwindows[iwin]->guientries["other_args"];
	std::string cur_args = ent.inp ? std::string(ent.inp->value()) : std::string("");
	bool now_on = false;
	std::string updated = relion_neon::toggleFlagToken(cur_args, "--keep_scratch", now_on);
	ent.setValue(updated);
	gui_jobwindows[iwin]->myjob.joboptions["other_args"].value = updated;
	fl_message("--keep_scratch is now %s in Additional arguments (Running tab).", now_on ? "ENABLED" : "DISABLED");
}

void GuiMainWindow::cb_neon_toggle_reuse_scratch(Fl_Widget*, void* v)
{
	GuiMainWindow *T = (GuiMainWindow*)v;
	int iwin = -1;
	if (!T->getActiveRefineJobWindow(iwin, "Toggle --reuse_scratch"))
		return;
	GuiEntry &ent = gui_jobwindows[iwin]->guientries["other_args"];
	std::string cur_args = ent.inp ? std::string(ent.inp->value()) : std::string("");
	bool now_on = false;
	std::string updated = relion_neon::toggleFlagToken(cur_args, "--reuse_scratch", now_on);
	ent.setValue(updated);
	gui_jobwindows[iwin]->myjob.joboptions["other_args"].value = updated;
	fl_message("--reuse_scratch is now %s in Additional arguments (Running tab).", now_on ? "ENABLED" : "DISABLED");
}

void GuiMainWindow::cb_neon_toggle_blush_skip_spectral(Fl_Widget*, void* v)
{
	GuiMainWindow *T = (GuiMainWindow*)v;
	int iwin = -1;
	if (!T->getActiveRefineJobWindow(iwin, "Toggle --blush_skip_spectral_trailing"))
		return;
	GuiEntry &ent = gui_jobwindows[iwin]->guientries["other_args"];
	std::string cur_args = ent.inp ? std::string(ent.inp->value()) : std::string("");
	bool already_on = relion_neon::hasFlagToken(cur_args, "--blush_skip_spectral_trailing");
	if (!already_on)
	{
		int ok = fl_choice(
			"WARNING: --blush_skip_spectral_trailing disables Blush spectral trailing.\n"
			"This changes the regularization math and should only be used if explicitly intended.\n\n"
			"Add --blush_skip_spectral_trailing to Additional arguments?",
			"Cancel", "Add Flag", NULL);
		if (ok != 1)
			return;
	}
	bool now_on = false;
	std::string updated = relion_neon::toggleFlagToken(cur_args, "--blush_skip_spectral_trailing", now_on);
	ent.setValue(updated);
	gui_jobwindows[iwin]->myjob.joboptions["other_args"].value = updated;
}

void GuiMainWindow::cb_neon_set_scale_100(Fl_Widget*, void* v)
{
	GuiMainWindow *T = (GuiMainWindow*)v;
	relion_neon::savePersistedUiScale(1.0);
	T->applyScale(1.0, true);
	T->syncNeonMenuState();
}

void GuiMainWindow::cb_neon_set_scale_120(Fl_Widget*, void* v)
{
	GuiMainWindow *T = (GuiMainWindow*)v;
	relion_neon::savePersistedUiScale(1.2);
	T->applyScale(1.2, true);
	T->syncNeonMenuState();
}

void GuiMainWindow::cb_neon_set_scale_140(Fl_Widget*, void* v)
{
	GuiMainWindow *T = (GuiMainWindow*)v;
	relion_neon::savePersistedUiScale(1.4);
	T->applyScale(1.4, true);
	T->syncNeonMenuState();
}

void GuiMainWindow::cb_neon_set_refresh_2(Fl_Widget*, void* v)
{
	GuiMainWindow *T = (GuiMainWindow*)v;
	T->update_every_sec = 2;
	Fl::remove_timeout(Gui_Timer_CB, (void*)T);
	Fl::add_timeout(T->update_every_sec, Gui_Timer_CB, (void*)T);
	T->syncNeonMenuState();
}

void GuiMainWindow::cb_neon_set_refresh_5(Fl_Widget*, void* v)
{
	GuiMainWindow *T = (GuiMainWindow*)v;
	T->update_every_sec = 5;
	Fl::remove_timeout(Gui_Timer_CB, (void*)T);
	Fl::add_timeout(T->update_every_sec, Gui_Timer_CB, (void*)T);
	T->syncNeonMenuState();
}

void GuiMainWindow::cb_neon_set_refresh_pause(Fl_Widget*, void* v)
{
	GuiMainWindow *T = (GuiMainWindow*)v;
	T->update_every_sec = 0;
	Fl::remove_timeout(Gui_Timer_CB, (void*)T);
	T->syncNeonMenuState();
}

void GuiMainWindow::cb_neon_set_local_cache_dir(Fl_Widget*, void* v)
{
	GuiMainWindow *T = (GuiMainWindow*)v;
	if (T == NULL)
		return;
	const char *cur = getenv("RELION_LOCAL_CACHE_DIR");
	const bool had_prev = (cur != NULL);
	const std::string prev_val = had_prev ? std::string(cur) : std::string("");
	const char *res = fl_input(
		"Local NVMe cache directory (RELION_LOCAL_CACHE_DIR).\n"
		"Auto-activates ONLY for remote NFS/SMB particle stacks (zero overhead on local NVMe).\n"
		"Legacy --scratch_dir / --keep_scratch / --reuse_scratch / --preread_images remain unaffected.\n"
		"Leave empty to clear:",
		(cur != NULL) ? cur : "");
	if (res == NULL)
		return;
	std::string s(res);
	while (!s.empty() && std::isspace((unsigned char)s.front())) s.erase(s.begin());
	while (!s.empty() && std::isspace((unsigned char)s.back())) s.pop_back();
	while (s.size() > 1 && s.back() == '/') s.pop_back();
	if (s.empty())
	{
		unsetenv("RELION_LOCAL_CACHE_DIR");
		relion_neon::savePersistedLocalCacheDir("");
		relion_cache::reloadConfig();
		T->syncNeonMenuState();
		return;
	}
	if (!relion_neon::isSafeRcPath(s))
	{
		fl_message("Please enter a valid absolute local directory path (no '..', '.', or spaces).");
		return;
	}

	// Walk up to nearest existing ancestor to reject remote NFS/SMB mounts BEFORE creating dirs!
	struct stat st_target;
	if (::stat(s.c_str(), &st_target) == 0 && !S_ISDIR(st_target.st_mode))
	{
		fl_message("'%s' exists and is not a directory.", s.c_str());
		return;
	}
	std::string probe = s;
	struct stat st_probe;
	while (::stat(probe.c_str(), &st_probe) != 0)
	{
		size_t slash = probe.find_last_of('/');
		if (slash == std::string::npos || slash == 0)
		{
			probe = "/";
			break;
		}
		probe = probe.substr(0, slash);
	}
	if (relion_cache::isRemotePath(probe, /*ignore_force=*/true))
	{
		fl_message("'%s' resides on a remote filesystem (%s).\nPlease choose a local NVMe/SSD path instead.",
		           s.c_str(), relion_cache::describePathFilesystem(probe).c_str());
		return;
	}

	setenv("RELION_LOCAL_CACHE_DIR", s.c_str(), 1);
	relion_cache::reloadConfig();
	if (relion_cache::getMode() > 0 && relion_cache::getCacheDir().empty())
	{
		// Roll back unwritable/rejected path cleanly and inform the user
		if (had_prev)
			setenv("RELION_LOCAL_CACHE_DIR", prev_val.c_str(), 1);
		else
			unsetenv("RELION_LOCAL_CACHE_DIR");
		relion_cache::reloadConfig();
		fl_message("Could not create or write to local cache directory '%s'.\nCheck permissions and ensure it is on a local filesystem.", s.c_str());
		return;
	}
	relion_neon::savePersistedLocalCacheDir(s);
	T->syncNeonMenuState();
}

void GuiMainWindow::cb_neon_set_local_cache_gb(Fl_Widget*, void* v)
{
	GuiMainWindow *T = (GuiMainWindow*)v;
	if (T == NULL)
		return;
	const char *cur = getenv("RELION_LOCAL_CACHE_GB");
	const char *res = fl_input(
		"Maximum local NVMe cache size in GiB (RELION_LOCAL_CACHE_GB, automatic LRU eviction).\n"
		"Leave empty to use default (50%% of local drive up to 500 GiB):",
		(cur != NULL) ? cur : "");
	if (res == NULL)
		return;
	std::string s(res);
	while (!s.empty() && std::isspace((unsigned char)s.front())) s.erase(s.begin());
	while (!s.empty() && std::isspace((unsigned char)s.back())) s.pop_back();
	if (s.empty())
	{
		unsetenv("RELION_LOCAL_CACHE_GB");
		relion_neon::savePersistedLocalCacheGb("");
	}
	else
	{
		char *endp = NULL;
		double val = std::strtod(s.c_str(), &endp);
		if (endp == s.c_str() || *endp != '\0' || !std::isfinite(val) || val < 1.0 || val > 100000.0)
		{
			fl_message("Please enter a valid cache size in GiB between 1 and 100000, or leave empty for default.");
			return;
		}
		std::ostringstream oss;
		oss << (long long)std::llround(val);
		s = oss.str();
		setenv("RELION_LOCAL_CACHE_GB", s.c_str(), 1);
		relion_neon::savePersistedLocalCacheGb(s);
	}
	relion_cache::reloadConfig();
	T->syncNeonMenuState();
}

void GuiMainWindow::cb_neon_set_local_cache_mode(Fl_Widget*, void* v)
{
	GuiMainWindow *T = (GuiMainWindow*)v;
	if (T == NULL || T->menubar == NULL || T->menubar->mvalue() == NULL || T->menubar->mvalue()->label() == NULL)
		return;
	const char *lbl = T->menubar->mvalue()->label();
	if (std::strstr(lbl, "Off") != NULL)
		setenv("RELION_LOCAL_CACHE", "0", 1);
	else if (std::strstr(lbl, "=2") != NULL)
		setenv("RELION_LOCAL_CACHE", "2", 1);
	else
		unsetenv("RELION_LOCAL_CACHE");
	relion_cache::reloadConfig();
	T->syncNeonMenuState();
}

void GuiMainWindow::cb_neon_toggle_async_3d_write(Fl_Widget*, void* v)
{
	GuiMainWindow *T = (GuiMainWindow*)v;
	if (T == NULL) return;
	const char *cur = getenv("RELION_ASYNC_3D_WRITE");
	if (cur != NULL && cur[0] != '\0' && std::atoi(cur) <= 0)
		unsetenv("RELION_ASYNC_3D_WRITE");
	else
		setenv("RELION_ASYNC_3D_WRITE", "0", 1);
	T->syncNeonMenuState();
}

void GuiMainWindow::cb_neon_toggle_movie_prefetch(Fl_Widget*, void* v)
{
	GuiMainWindow *T = (GuiMainWindow*)v;
	if (T == NULL) return;
	const char *cur = getenv("RELION_MOVIE_PREFETCH");
	if (cur != NULL && cur[0] != '\0' && std::atoi(cur) <= 0)
		unsetenv("RELION_MOVIE_PREFETCH");
	else
		setenv("RELION_MOVIE_PREFETCH", "0", 1);
	T->syncNeonMenuState();
}

void GuiMainWindow::cb_neon_toggle_local_stage_out(Fl_Widget*, void* v)
{
	GuiMainWindow *T = (GuiMainWindow*)v;
	if (T == NULL) return;
	const char *cur = getenv("RELION_LOCAL_STAGE_OUT");
	if (cur != NULL && cur[0] != '\0' && std::atoi(cur) <= 0)
		unsetenv("RELION_LOCAL_STAGE_OUT");
	else
		setenv("RELION_LOCAL_STAGE_OUT", "0", 1);
	T->syncNeonMenuState();
}

void GuiMainWindow::cb_neon_show_storage_status(Fl_Widget*, void* v)
{
	(void)v;
	relion_cache::reloadConfig();
	const bool is_remote = relion_cache::isRemotePath(".", /*ignore_force=*/true);
	const std::string proj_fs = relion_cache::describePathFilesystem(".");
	const std::string cdir = relion_cache::getCacheDir();
	const char *raw_cdir = getenv("RELION_LOCAL_CACHE_DIR");
	const int cmode = relion_cache::getMode();
	const char *legacy_sdir = getenv("RELION_SCRATCH_DIR");

	std::ostringstream oss;
	oss << "RELION-5 Neon v5.0.8 - Storage and Local NVMe Cache Status\n";
	oss << "========================================================\n\n";
	oss << "Project Directory Filesystem:  " << proj_fs << (is_remote ? " (Remote / Slow Storage Detected)" : " (Local Storage)") << "\n\n";
	oss << "Persistent Source-Mirrored Local NVMe Cache:\n";
	oss << "  Mode (RELION_LOCAL_CACHE):          "
	    << (cmode == 0 ? "0 (OFF / Legacy only)" : (cmode == 2 ? "2 (ON + Live Bitwise Self-Check)" : "1 (ON, auto on remote mounts)")) << "\n";
	oss << "  Cache Dir (RELION_LOCAL_CACHE_DIR): ";
	if (!cdir.empty())
		oss << cdir << " (active)\n";
	else if (raw_cdir != NULL && raw_cdir[0] != '\0')
		oss << raw_cdir << (cmode == 0 ? " (disabled by mode=0)\n" : " (unusable / not writable or remote)\n");
	else
		oss << "(not configured)\n";
	if (!cdir.empty())
		oss << "  Budget (RELION_LOCAL_CACHE_GB):     " << relion_cache::getCacheBudgetGb() << " GiB (automatic LRU eviction)\n";
	oss << "\nLegacy RELION Scratch Compatibility (100% Preserved):\n";
	oss << "  Default RELION_SCRATCH_DIR:      " << ((legacy_sdir && legacy_sdir[0]) ? legacy_sdir : "(unset)") << "\n";
	oss << "  Precedence: --preread_images, --scratch_dir (--keep_scratch/--reuse_scratch),\n";
	oss << "              and --auto_scratch ALWAYS take precedence over RELION_LOCAL_CACHE_DIR.\n";
	oss << "  Default job.star compatibility:  100% Stock RELION 5.1.1 zero-warning clean.\n";

	ShowHelpText info(oss.str().c_str());
}

void GuiMainWindow::cb_neon_show_settings(Fl_Widget*, void* v)
{
	GuiMainWindow *T = (GuiMainWindow*)v;
	std::ostringstream oss;
	oss << "RELION-5 Neon - Active Performance & UI Settings\n";
	oss << "================================================\n\n";
	oss << "UI Scale:          " << (int)std::lround(T->ui_scale * 100.0) << "% (persisted in ~/.relion_neon_rc)\n";
	oss << "Log Refresh Rate:  " << (T->update_every_sec > 0 ? (std::to_string(T->update_every_sec) + " s") : "Paused") << "\n\n";
	oss << "Blush Environment (inherited by local & queued jobs):\n";
	oss << "  Persistent GPU Daemon:  " << (relion_neon::envFlagIsTrue("RELION_BLUSH_NO_DAEMON") ? "OFF (RELION_BLUSH_NO_DAEMON=1)" : "ON (default)") << "\n";
	const char *prec = getenv("RELION_BLUSH_PRECISION");
	oss << "  Precision:              " << ((prec && prec[0]) ? prec : "fp32 (lossless default)") << "\n";
	const char *bsz = getenv("RELION_BLUSH_BATCH_SIZE");
	oss << "  Batch Size:             " << ((bsz && bsz[0]) ? bsz : "default") << "\n";
	oss << "  Keep Temp Files:        " << (relion_neon::envFlagIsTrue("RELION_BLUSH_KEEP_FILES") ? "ON" : "OFF (default, /dev/shm auto-cleanup)") << "\n";
	oss << "  torch.compile:          " << (relion_neon::envFlagIsTrue("RELION_BLUSH_COMPILE") ? "ON" : "OFF (default)") << "\n";
	const char *blush_mpi = getenv("RELION_BLUSH_MPI_PARALLEL");
	oss << "  MPI Class3D Parallel:   " << ((blush_mpi && blush_mpi[0]) ? blush_mpi : "1 (default ON)") << "\n\n";

	oss << "Neon v5.0.8 Runtime Optimizations (0=off, 1=on default, 2=live self-check):\n";
	auto showOpt = [&](const char *name, const char *def_label) {
		const char *val = getenv(name);
		oss << "  " << name << ": " << ((val && val[0]) ? val : def_label) << "\n";
	};
	showOpt("RELION_STOCK_PARITY", "0 (default OFF; 1 disables Neon runtime opts)");
	showOpt("RELION_LOCAL_CACHE", "1 (default ON for remote mounts)");
	showOpt("RELION_LOCAL_CACHE_DIR", "(not set)");
	showOpt("RELION_LOCAL_CACHE_GB", "(auto 50% up to 500 GiB)");
	showOpt("RELION_ASYNC_3D_WRITE", "1 (default ON)");
	showOpt("RELION_MOVIE_PREFETCH", "1 (default ON)");
	showOpt("RELION_LOCAL_STAGE_OUT", "1 (default ON)");
	showOpt("RELION_IO_NFS_OPT", "1 (default ON)");
	showOpt("RELION_AUTO_SCRATCH_ROOT", "(auto /tmp or $TMPDIR)");
	showOpt("RELION_SIDESPLITTER_AUTO_GPU", "1 (default ON)");
	showOpt("RELION_VDAM_PIPE_OPT", "1 (default ON)");
	showOpt("RELION_VDAM_MGPU_OPT", "1 (default ON)");
	showOpt("RELION_REFINE_THR_OPT", "1 (default ON)");
	showOpt("RELION_MAX_GPU_SCORERS", "8 (default)");
	showOpt("RELION_RECON_SLAB_GPU", "1 (default ON)");
	showOpt("RELION_RECON_SLAB_2STREAM", "1 (default ON)");
	showOpt("RELION_MULTIBODY_GPU_OPT", "1 (default ON)");
	showOpt("RELION_MULTIBODY_HOST_MEM", "1 (default ON)");
	showOpt("RELION_BP_COMPACT", "1 (default ON)");
	showOpt("RELION_CTF_REG_FAST", "1 (default ON)");
	showOpt("RELION_CTF_GPU_OPT", "1 (default ON)");
	showOpt("RELION_PREPROCESS_OPT", "1 (default ON)");
	showOpt("RELION_SUBTRACT_OPT", "1 (default ON)");
	showOpt("RELION_LOCRES_GPU_FAST", "1 (default ON)");
	showOpt("RELION_SKIP_ALIGN_DBUF", "1 (default ON)");
	showOpt("RELION_TOMO_REFINE_OPT", "1 (default ON)");
	showOpt("RELION_POLISH_GPU_ASYNC", "1 (default ON)");
	showOpt("RELION_POLISH_GPU_FP32", "0 (default OFF, exact FP64)");
	showOpt("RELION_SMALL_L2_OPT", "1 (default ON)");
	oss << "\nWarp / WarpTools Out-of-Process Bridge (v5.0.8):\n";
	showOpt("WARP_ENV_PREFIX", "(auto-discovered)");
	showOpt("RELION_WARP_BIN", "(auto-discovered)");
	showOpt("RELION_WARP_MODEL_DIR", "(auto-discovered)");
	showOpt("RELION_WARP_SCRATCH_DIR", "(auto local NVMe / tmp)");
	showOpt("RELION_WARP_PYTHON", "(auto-discovered)");
	showOpt("WARP_MODELS", "(not set)");
	oss << "\n";

	int iwin = browser->value() - 1;
	if (!T->is_showing_initial_screen && iwin >= 0 && iwin < T->nr_browse_tabs &&
	    gui_jobwindows[iwin] != NULL &&
	    gui_jobwindows[iwin]->guientries.find("other_args") != gui_jobwindows[iwin]->guientries.end())
	{
		GuiEntry &ent = gui_jobwindows[iwin]->guientries["other_args"];
		std::string args = ent.inp ? std::string(ent.inp->value()) : "";
		oss << "Current Job Additional Arguments (standard job.star):\n";
		oss << "  " << (args.empty() ? "(none)" : args) << "\n";
	}

	ShowHelpText info(oss.str().c_str());
}

void GuiMainWindow::loadNeonExternalPreset(const char *preset_title, const char *tool_name,
                                           const std::vector<std::pair<std::string, std::string> > &params,
                                           const char *usage_hint)
{
	int ext_iwin = -1;
	for (int t = 0; t < nr_browse_tabs; t++)
	{
		if (gui_jobwindows[t] != NULL && gui_jobwindows[t]->myjob.type == PROC_EXTERNAL)
		{
			ext_iwin = t;
			break;
		}
	}
	if (ext_iwin < 0)
	{
		fl_alert("External job tab is not available in this window.");
		return;
	}

	current_job = -1;
	browser->select(ext_iwin + 1);
	cb_select_browsegroup_i(false);
	if (!maingui_do_read_only && run_button != NULL)
		run_button->activate();

	JobWindow *jw = gui_jobwindows[ext_iwin];
	jw->myjob.joboptions["fn_exe"].setString("relion_neon_gui_tool");
	jw->myjob.joboptions["in_mov"].setString("");
	jw->myjob.joboptions["in_mic"].setString("");
	jw->myjob.joboptions["in_part"].setString("");
	jw->myjob.joboptions["in_coords"].setString("");
	jw->myjob.joboptions["in_3dref"].setString("");
	jw->myjob.joboptions["in_mask"].setString("");
	if (jw->myjob.joboptions.find("other_args") != jw->myjob.joboptions.end())
		jw->myjob.joboptions["other_args"].setString("");

	for (int p = 1; p <= 10; p++)
	{
		std::string kl = "param" + integerToString(p) + "_label";
		std::string kv = "param" + integerToString(p) + "_value";
		jw->myjob.joboptions[kl].setString("");
		jw->myjob.joboptions[kv].setString("");
	}

	jw->myjob.joboptions["param1_label"].setString("tool");
	jw->myjob.joboptions["param1_value"].setString(tool_name);
	for (size_t i = 0; i < params.size() && (i + 2) <= 10; i++)
	{
		std::string kl = "param" + integerToString((int)(i + 2)) + "_label";
		std::string kv = "param" + integerToString((int)(i + 2)) + "_value";
		jw->myjob.joboptions[kl].setString(params[i].first);
		jw->myjob.joboptions[kv].setString(params[i].second);
	}

	jw->updateMyGui();
	jw->updateMyJob();
	if (jw->tabs != NULL && jw->tab1 != NULL)
		jw->tabs->value(jw->tab1);
	redraw();

	if (usage_hint != NULL && usage_hint[0] != '\0')
		fl_message("Loaded RELION-5 Neon preset: %s\n\n%s", preset_title, usage_hint);
}

void GuiMainWindow::cb_neon_preset_recovar(Fl_Widget*, void* v)
{
	GuiMainWindow *T = (GuiMainWindow*)v;
	std::vector<std::pair<std::string, std::string> > params;
	params.push_back(std::make_pair("zdim", "4"));
	params.push_back(std::make_pair("gpu", "0"));
	T->loadNeonExternalPreset(
		"RECOVAR Continuous Heterogeneity", "recovar", params,
		"1. On the Input tab, select Input particles (refined _data.star) and optional Input 3D mask (defaults to from_halfmaps if omitted).\n"
		"2. On the Params tab, adjust zdim (>= 4 enforced automatically) and GPU ID (extra CLI flags can be placed in Running -> Additional arguments).\n"
		"3. Click Run! Runs inside the isolated Python 3.11 recovar-neon JAX/CUDA environment.");
}

void GuiMainWindow::cb_neon_preset_rebalance(Fl_Widget*, void* v)
{
	GuiMainWindow *T = (GuiMainWindow*)v;
	std::vector<std::pair<std::string, std::string> > params;
	params.push_back(std::make_pair("sym", "C1"));
	params.push_back(std::make_pair("rank_by", "auto"));
	params.push_back(std::make_pair("bins", "200"));
	params.push_back(std::make_pair("cap_multiplier", "1.5"));
	params.push_back(std::make_pair("target_n", "0"));
	T->loadNeonExternalPreset(
		"Orientation Rebalance (orient --rebalance)", "rebalance", params,
		"1. On the Input tab, select Input particles (refined _data.star).\n"
		"2. On the Params tab, set sym, cap_multiplier (default 1.5), and optional target_n (0 = auto).\n"
		"3. Click Run! Outputs particles_rebalanced.star as a pipeline Particle node.");
}

void GuiMainWindow::cb_neon_preset_posthoc_spisonet(Fl_Widget*, void* v)
{
	GuiMainWindow *T = (GuiMainWindow*)v;
	std::vector<std::pair<std::string, std::string> > params;
	params.push_back(std::make_pair("epochs", "5"));
	params.push_back(std::make_pair("n_subvolume", "200"));
	params.push_back(std::make_pair("gpu", "0"));
	params.push_back(std::make_pair("angpix", "-1"));
	T->loadNeonExternalPreset(
		"Post-Hoc spIsoNet Anisotropy Restore", "posthoc_spisonet", params,
		"1. On the Input tab, select Input 3D reference (*half1*.mrc - half2 is auto-paired!) and Input 3D mask.\n"
		"2. On the Params tab, adjust epochs (default 5), n_subvolume (200), GPU ID, and optional calibrated angpix.\n"
		"3. Click Run! Tip: you can also enable this directly inside any PostProcess job's Neon tab.");
}

void GuiMainWindow::cb_neon_preset_diag_orient(Fl_Widget*, void* v)
{
	GuiMainWindow *T = (GuiMainWindow*)v;
	std::vector<std::pair<std::string, std::string> > params;
	params.push_back(std::make_pair("sym", "C1"));
	params.push_back(std::make_pair("angpix", "-1"));
	T->loadNeonExternalPreset(
		"3DFSC and Orientation Diagnostics", "diag_orient", params,
		"1. On the Input tab, select Input 3D reference (*half1*.mrc), Input 3D mask, and/or Input particles (_data.star).\n"
		"2. On the Params tab, set point-group symmetry (sym) and optional angpix.\n"
		"3. Click Run! Writes neon_orient_diag.json and neon_orient_diag.png.");
}

void GuiMainWindow::cb_neon_preset_diag_class3d(Fl_Widget*, void* v)
{
	GuiMainWindow *T = (GuiMainWindow*)v;
	std::vector<std::pair<std::string, std::string> > params;
	params.push_back(std::make_pair("class3d_dir", ""));
	T->loadNeonExternalPreset(
		"Class3D Convergence Diagnostics", "diag_class3d", params,
		"1. Select Input particles from a Class3D job (its directory is used automatically), OR fill class3d_dir on the Params tab.\n"
		"2. Click Run! Computes per-iteration class switching, entropy, and P_max plots.");
}

void GuiMainWindow::cb_neon_preset_diag_scale(Fl_Widget*, void* v)
{
	GuiMainWindow *T = (GuiMainWindow*)v;
	std::vector<std::pair<std::string, std::string> > params;
	T->loadNeonExternalPreset(
		"Per-Particle Scale Audit", "diag_scale", params,
		"1. On the Input tab, select Input particles (_data.star from a per-particle-scale run).\n"
		"2. Click Run! Audits _rlnCtfScalefactor distribution, clustering, and correlation with defocus/class.");
}

void GuiMainWindow::cb_neon_preset_diag_ctf(Fl_Widget*, void* v)
{
	GuiMainWindow *T = (GuiMainWindow*)v;
	std::vector<std::pair<std::string, std::string> > params;
	params.push_back(std::make_pair("fit_planes", "Yes"));
	params.push_back(std::make_pair("min_particles_per_mic", "15"));
	params.push_back(std::make_pair("apix", "-1"));
	T->loadNeonExternalPreset(
		"CTF and Tilted-Ice Plane Diagnostics", "diag_ctf", params,
		"1. On the Input tab, select Input particles (particles.star or CtfRefine output).\n"
		"2. On the Params tab, choose whether to fit robust Huber 2D tilted-ice planes (fit_planes=Yes/No), minimum particles per micrograph, and optional pixel size (-1 = from STAR).\n"
		"3. Click Run! Writes ctf_diag.json and ctf_diag.png.");
}

void GuiMainWindow::cb_neon_preset_csparc2star(Fl_Widget*, void* v)
{
	GuiMainWindow *T = (GuiMainWindow*)v;
	std::vector<std::pair<std::string, std::string> > params;
	params.push_back(std::make_pair("cs_file", ""));
	params.push_back(std::make_pair("passthrough", ""));
	params.push_back(std::make_pair("copy_alpha", "No"));
	params.push_back(std::make_pair("copy_anisomag", "No"));
	T->loadNeonExternalPreset(
		"CryoSPARC to STAR (pyem v0.69)", "csparc2star", params,
		"1. On the Params tab, enter cs_file (path to CryoSPARC .cs file) and optional passthrough .cs file (leave blank if unused).\n"
		"2. Set copy_alpha / copy_anisomag to Yes if converting CryoSPARC per-particle scales or anisotropic mag.\n"
		"3. Click Run! Outputs particles_converted.star as a pipeline Particle node.");
}

void GuiMainWindow::cb_neon_warp_probe(Fl_Widget*, void* v)
{
	(void)v;
	std::ostringstream oss;
	oss << "RELION-5 Neon v5.0.8 - Warp / WarpTools Environment Probe\n";
	oss << "=========================================================\n\n";
	FILE *fp = popen("relion_warp probe --allow-missing 2>&1", "r");
	if (fp == NULL)
	{
		oss << "ERROR: Failed to launch relion_warp probe.\n";
	}
	else
	{
		char buf[512];
		while (fgets(buf, sizeof(buf), fp) != NULL)
			oss << buf;
		int rc = pclose(fp);
		if (rc != 0)
			oss << "\n(relion_warp probe exited with status " << rc << ")\n";
	}
	oss << "\nTip: Install or update the isolated GPL-3.0 Warp environment via:\n"
	    << "  ./scripts/install_relion_neon.sh --tools warp\n"
	    << "or ./neon_tools/warp/install_warp_env.sh --from-source\n";
	ShowHelpText info(oss.str().c_str());
}

void GuiMainWindow::cb_neon_preset_warp_mask_mics(Fl_Widget*, void* v)
{
	GuiMainWindow *T = (GuiMainWindow*)v;
	std::vector<std::pair<std::string, std::string> > params;
	params.push_back(std::make_pair("masks_star", ""));
	params.push_back(std::make_pair("mask_engine", "boxnet3"));
	params.push_back(std::make_pair("feather_angst", "40"));
	params.push_back(std::make_pair("fill_mode", "mean"));
	params.push_back(std::make_pair("max_mask_pct", "95"));
	params.push_back(std::make_pair("gpu", "0"));
	T->loadNeonExternalPreset(
		"Standalone Contaminant-Masked Micrographs", "warp_mask_micrographs", params,
		"1. On the Input tab, select Input micrographs (corrected_micrographs.star).\n"
		"2. On the Params tab, optionally provide masks_star (leave empty to auto-generate BoxNet3 contaminant masks), feather_angst (40 A cosine taper), fill_mode (mean or noise), and GPU ID.\n"
		"3. Click Run! Outputs masked_micrographs.star + mask_map.json for external CTF estimation (CTFFIND / CryoSPARC) without altering original micrographs.");
}

void GuiMainWindow::cb_neon_preset_warp_import_polish(Fl_Widget*, void* v)
{
	GuiMainWindow *T = (GuiMainWindow*)v;
	std::vector<std::pair<std::string, std::string> > params;
	params.push_back(std::make_pair("warp_dir", ""));
	params.push_back(std::make_pair("movies_dir", ""));
	params.push_back(std::make_pair("angpix", "0.885"));
	params.push_back(std::make_pair("dose_per_frame", "1.0"));
	params.push_back(std::make_pair("bin_factor", "1.0"));
	params.push_back(std::make_pair("voltage", "300"));
	params.push_back(std::make_pair("cs", "2.7"));
	params.push_back(std::make_pair("gainref", ""));
	T->loadNeonExternalPreset(
		"Import External Warp Folder for Bayesian Polishing", "warp_import_polish", params,
		"1. On the Params tab, enter warp_dir (external Windows Warp 1.0.9 or Linux WarpTools folder with *.xml & average/), movies_dir (raw movies), raw pixel size (angpix), and dose_per_frame.\n"
		"2. Optionally select an external Warp particles.star on the Input tab (Input particles) to upgrade it to RELION-5 data_optics format.\n"
		"3. Click Run! Emits corrected_micrographs.star + per-movie *_shifts.star ready directly for RELION Bayesian Polishing.");
}

void GuiMainWindow::cb_neon_preset_warp_boxnet2_import(Fl_Widget*, void* v)
{
	GuiMainWindow *T = (GuiMainWindow*)v;
	std::vector<std::pair<std::string, std::string> > params;
	params.push_back(std::make_pair("import_dir", ""));
	params.push_back(std::make_pair("msi", ""));
	params.push_back(std::make_pair("url", ""));
	params.push_back(std::make_pair("target_dir", ""));
	params.push_back(std::make_pair("model_name", "BoxNet2Mask_20180918"));
	params.push_back(std::make_pair("overwrite", "No"));
	T->loadNeonExternalPreset(
		"Import Windows Warp 1.0.9 BoxNet2 Model", "warp_boxnet2_import", params,
		"1. On the Params tab, specify one source: import_dir (existing Windows Warp boxnet2models/ folder), msi (local Warp_1.0.9.msi), or url (direct archive/ONNX URL).\n"
		"2. Leave target_dir blank to install into RELION_WARP_MODEL_DIR/boxnet2 (or ~/.cache/relion_neon/warp_models/boxnet2).\n"
		"3. Click Run! Converts TensorFlow FrozenGraph/SavedModel to ONNXRuntime-GPU format asynchronously.");
}

void GuiMainWindow::cb_quit(Fl_Widget* o, void* v)
{
	GuiMainWindow* T=(GuiMainWindow*)v;
	T->cb_quit_i();
}

void GuiMainWindow::cb_quit_i()
{
	Fl::remove_timeout(Gui_Timer_CB, (void*)this);
	for (Fl_Window *win = Fl::first_window(); win != NULL; win = Fl::first_window())
		win->hide();
	Fl::flush();
	exit(0);
}

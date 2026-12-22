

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
#include "src/gui_entries.h"

float fltkTextToFloat(const char* str)
{
	float result = -999.f;
	if (str == NULL)
		fl_message("ERROR: NULL entry for TextToFloat conversion. Check your inputs!");
	else
	{
		std::string mystring = std::string(str);
		if (mystring.substr(0,2) == "$$")
			return 0.f;
		char trailing = '\0';
		if (sscanf(str, "%f %c", &result, &trailing) != 1 || !std::isfinite(result))
		{
			result = -999.f;
			fl_message("ERROR: Invalid (non-numerical?) entry for TextToFloat conversion. Check your inputs!");
		}
	}
	return result;
}

// This allows CURRENT_ODIR browse buttons
std::string current_browse_directory;

namespace {
struct HelpWinCleanup
{
	Fl_Text_Display *disp;
	Fl_Text_Buffer *buff;
};

void cb_close_help_window(Fl_Widget *w, void *v)
{
	w->callback((Fl_Callback*)NULL, NULL);
	HelpWinCleanup *c = static_cast<HelpWinCleanup*>(v);
	if (c != NULL)
	{
		if (c->disp != NULL)
			c->disp->buffer(NULL);
		delete c->buff;
		delete c;
	}
	w->hide();
	Fl::delete_widget(w);
}
} // anonymous namespace

ShowHelpText::ShowHelpText(const char *help)
{
	int w = relion_neon::scaled(660);
	int h = relion_neon::scaled(480);
	relion_neon::clampWindowToWorkArea(w, h);
	Fl_Double_Window *win = new Fl_Double_Window(w, h, "RELION-5 Neon - Help");
	win->color(NEON_BG_DARK);
	Fl_Text_Buffer *buff = new Fl_Text_Buffer();
	Fl_Text_Display *disp = new Fl_Text_Display(14, 14, w - 28, h - 28, "");
	disp->color(NEON_BG_DEEP);
	disp->textcolor(NEON_FG_TEXT);
	disp->textsize(relion_neon::scaledFont(13));
	disp->buffer(buff);
	disp->wrap_mode(Fl_Text_Display::WRAP_AT_BOUNDS, 0);
	win->resizable(disp);
	win->size_range(400, 260);
	HelpWinCleanup *cleanup = new HelpWinCleanup{disp, buff};
	win->callback(cb_close_help_window, cleanup);
	win->end();
	buff->text(help ? help : "");
	win->show();
}

ShowHelpText::~ShowHelpText(){};

void GuiEntry::clear()
{
	deactivate_option = -1;
	/*
	//joboption.clear();
	if (inp != NULL)
	{
		delete inp;
		inp = NULL;
	}
	if (help != NULL)
	{
		delete help;
		help = NULL;
	}
	if (browse != NULL)
	{
		delete browse;
		browse = NULL;
	}
	if (choice != NULL)
	{
		delete choice;
		choice = NULL;
	}
	if (menu != NULL)
	{
		delete menu;
		menu = NULL;
	}
	if (my_deactivate_group != NULL)
	{
		delete my_deactivate_group;
		my_deactivate_group = NULL;
	}
	if (slider != NULL)
	{
		delete slider;
		slider = NULL;
	}
	*/

}
bool create_scheduler_gui;

void GuiEntry::initialise(int x, int y, Fl_Group * deactivate_this_group, bool _actually_activate, int height, int wcol2, int wcol3)
{
	base_x = x;
	base_y = y;
	base_h = height;
	base_wcol2 = wcol2;
	base_wcol3 = wcol3;

	const int font_sz = relion_neon::scaledFont(ENTRY_FONTSIZE);

	// The input field
	int mywidth = (joboption.joboption_type == JOBOPTION_SLIDER && !create_scheduler_gui) ? 50 : wcol2;
	inp = new Fl_Input(x, y, mywidth, height, joboption.label_gui.c_str());
	inp->color(GUI_INPUT_COLOR);
	inp->textcolor(NEON_FG_TEXT);
	inp->labelcolor(NEON_FG_TEXT);
	inp->textsize(font_sz);
	inp->labelsize(font_sz);
	inp->value(joboption.default_value.c_str());

	// Display help button if needed
	if (joboption.helptext != "")
	{
	    	// The Help button
    		help = new Fl_Button( XCOL3, y, wcol3, height, "?");
	    	help->callback( cb_help, this );
	    	help->color(GUI_BUTTON_COLOR);
	    	help->labelcolor(NEON_FG_TEXT);
	    	help->labelsize(font_sz);
	}

	if (joboption.joboption_type == JOBOPTION_FILENAME)
	{
		// The Browse button
		browse = new Fl_Button( XCOL4, y, WCOL4, height, "Browse");
		browse->callback( cb_browse, this );
		browse->color(GUI_BUTTON_COLOR);
		browse->labelcolor(NEON_FG_TEXT);
		browse->labelsize(font_sz);
	}
	else if (joboption.joboption_type == JOBOPTION_INPUTNODE)
	{
		 // The Browse button
		browse = new Fl_Button( XCOL4, y, WCOL4, height, "Browse");
		browse->callback( cb_browse_node, this );
		browse->color(GUI_BUTTON_COLOR);
		browse->labelcolor(NEON_FG_TEXT);
		browse->labelsize(font_sz);
	}
	else if (joboption.joboption_type == JOBOPTION_RADIO || joboption.joboption_type == JOBOPTION_BOOLEAN)
	{

		if (!create_scheduler_gui)
		{
			choice = new Fl_Choice(x, y, wcol2, height);
			if (joboption.joboption_type == JOBOPTION_RADIO)
			{
				// Add all items to the menu
				int default_idx = 0;
				for (int i = 0; i < (int)joboption.radio_options.size(); i++)
				{
					// Add all items to the menu
					choice->add(joboption.radio_options[i].c_str());
					if (joboption.radio_options[i] == joboption.default_value)
						default_idx = i;
				}
				if (choice->size() > 1)
					choice->value(default_idx);
			}
			else // boolean
			{
				if (deactivate_this_group != NULL) {
					my_deactivate_group = deactivate_this_group;
					actually_activate = _actually_activate;
				}

				choice->menu(bool_options);
				if (joboption.default_value=="Yes")
					choice->picked(&bool_options[0]);
				else
					choice->picked(&bool_options[1]);
			}
			choice->callback(cb_menu, this);
			choice->textsize(font_sz);
			choice->textcolor(NEON_FG_TEXT);
			choice->labelcolor(NEON_FG_TEXT);

			menu = choice;
			menu->color(GUI_INPUT_COLOR);
			menu->textsize(font_sz);
		}
	}
	else if (joboption.joboption_type == JOBOPTION_SLIDER)
	{
		if (!create_scheduler_gui)
		{
			int floatwidth = 50;
			// Slider is shorter than wcol2, so that underlying input field becomes visible
			slider = new Fl_Slider(x + floatwidth, y, std::max(20, wcol2 - floatwidth), height);
			slider->type(1);
			slider->callback(cb_slider, this);
			slider->minimum(joboption.min_value);
			slider->maximum(joboption.max_value);
			slider->step(joboption.step_value);
			slider->type(FL_HOR_NICE_SLIDER);
			slider->color(NEON_BG_DEEP);
			slider->selection_color(NEON_CYAN);
			inp->callback(cb_input, this);
			inp->when(FL_WHEN_ENTER_KEY|FL_WHEN_NOT_CHANGED);

			// Set the default in the input and the slider:
			inp->value(joboption.default_value.c_str());
			slider->value(textToDouble(joboption.default_value));
		}
	}
}

void GuiEntry::applyScale(double scale, int tab_x, int tab_y, int extra_w)
{
	const int font_sz = relion_neon::scaledFont(ENTRY_FONTSIZE);
	const int rx = tab_x + (int)std::lround((double)(base_x - WCOL0) * scale);
	const int ry = tab_y + (int)std::lround((double)(base_y - (2 + TABHEIGHT)) * scale);
	const int rh = (int)std::lround((double)base_h * scale);
	const int grow = (base_x == XCOL2 && base_wcol2 == WCOL2)
	                 ? std::max(0, std::min(extra_w, (int)std::lround(380.0 * scale)))
	                 : 0;
	const int rw2 = (int)std::lround((double)base_wcol2 * scale);
	const int rw3 = (int)std::lround((double)base_wcol3 * scale);
	const int rw4 = (int)std::lround((double)WCOL4 * scale);

	if (inp != NULL)
	{
		if (slider != NULL)
		{
			int fw = (int)std::lround(50.0 * scale);
			inp->resize(rx, ry, fw, rh);
			slider->resize(rx + fw, ry, std::max(20, rw2 + grow - fw), rh);
		}
		else
		{
			inp->resize(rx, ry, rw2 + grow, rh);
		}
		inp->textsize(font_sz);
		inp->labelsize(font_sz);
	}
	if (choice != NULL)
	{
		choice->resize(rx, ry, rw2 + grow, rh);
		choice->textsize(font_sz);
		choice->labelsize(font_sz);
	}
	if (help != NULL)
	{
		int hx = tab_x + (int)std::lround((double)(XCOL3 - WCOL0) * scale) + grow;
		help->resize(hx, ry, rw3, rh);
		help->labelsize(font_sz);
	}
	if (browse != NULL)
	{
		int bx = tab_x + (int)std::lround((double)(XCOL4 - WCOL0) * scale) + grow;
		browse->resize(bx, ry, rw4, rh);
		browse->labelsize(font_sz);
	}
}
void GuiEntry::place(JobOption &_joboption, int &y, int _deactivate_option, Fl_Group * deactivate_this_group, bool actually_activate, int x, int h, int wcol2, int wcol3 )
{

	// Clear if existing
	clear();

	// What to do when continue is toggled
	deactivate_option = _deactivate_option;

	joboption = _joboption;

	// Add the entry to the window
	initialise(x, y, deactivate_this_group, actually_activate, h, wcol2, wcol3);

	// Update the Y-coordinate
	y += h + 2;
}

// Set the value back from the Fl_Input into the JobOption.value
void GuiEntry::setValue(std::string _value)
{
	joboption.value = _value;
	if (inp == NULL)
		return;
	inp->value(_value.c_str());

	// Also update menu or slider if necessary
	if (menu != NULL)
	{
		if (_value.substr(0,2) == "$$")
		{
			menu->add(_value.c_str());
			const Fl_Menu_Item *p = menu->find_item(_value.c_str());
			if (p != NULL) menu->picked(p);
		}
		else
		{
			const Fl_Menu_Item *p = menu->find_item(inp->value());
			if (p != NULL) menu->picked(p);
			// if we cant find the menu option, just pick first menu entry
			else if (menu->menu() != NULL) menu->picked(&menu->menu()[0]);
		}
	}
	if (slider != NULL)
	{
		if (_value.substr(0,2) != "$$")
			slider->value(fltkTextToFloat(inp->value()));
	}
}


void GuiEntry::deactivate(bool do_deactivate)
{
	if (do_deactivate)
	{
		if (inp)
			inp->deactivate();
		if (help)
			help->deactivate();
		if (browse)
			browse->deactivate();
		if (menu)
			menu->deactivate();
		if (slider)
			slider->deactivate();
	}
	else
	{
		if (inp)
			inp->activate();
		if (help)
			help->activate();
		if (browse)
			browse->activate();
		if (menu)
			menu->activate();
		if (slider)
			slider->activate();
	}

}

// Help button call-back functions
void GuiEntry::cb_help(Fl_Widget* o, void* v)
{

	GuiEntry* T=(GuiEntry*)v;
	T->cb_help_i();
}

void GuiEntry::cb_help_i()
{
	ShowHelpText help(joboption.helptext.c_str());
}

void GuiEntry::cb_browse(Fl_Widget* o, void* v)
{

	GuiEntry* T=(GuiEntry*)v;
	T->cb_browse_i();
}


void GuiEntry::cb_browse_i()
{
	if (inp == NULL) return;
	Fl_File_Chooser chooser("", joboption.pattern.c_str(), Fl_File_Chooser::SINGLE, "RELION-5 Neon - Browse");

	FileName mydir = joboption.directory;
	mydir.replaceAllSubstrings("CURRENT_ODIR", current_browse_directory);
	chooser.directory(mydir.c_str());
	chooser.color(GUI_BACKGROUND_COLOR);
	chooser.textsize(relion_neon::scaledFont(13));
	chooser.show();

	// Block until user picks something.
	while(chooser.shown()) {
		Fl::wait();
	}

	if ( chooser.value() == NULL ) {
		return;
	}

	char relname[FL_PATH_MAX];
	fl_filename_relative(relname,sizeof(relname),chooser.value());

	FileName fn_pre, fn_jobnr, fn_post, fn_out;
	decomposePipelineSymlinkName(relname, fn_pre, fn_jobnr, fn_post);
	fn_out = fn_pre + fn_jobnr + fn_post;

	inp->value(fn_out.c_str());
}


void GuiEntry::cb_browse_node(Fl_Widget* o, void* v) {
	GuiEntry* T=(GuiEntry*)v;
	T->cb_browse_node_i();
}


void GuiEntry::cb_browse_node_i() {
	if (inp == NULL) return;
	Fl_File_Chooser chooser("", joboption.pattern.c_str(), Fl_File_Chooser::SINGLE, "RELION-5 Neon - Browse Node");

	FileName mylabel = joboption.node_type;
	std::string fn_dir = (joboption.node_type_depth == 1) ?
		".Nodes/" + mylabel.beforeFirstOf(".") : ".Nodes/" + mylabel.beforeNthOf('.', joboption.node_type_depth);

	chooser.directory(fn_dir.c_str());
	chooser.color(GUI_BACKGROUND_COLOR);
	chooser.textsize(relion_neon::scaledFont(13));
	chooser.show();

	// Block until user picks something.
	while(chooser.shown()) {
		Fl::wait();
	}

	if ( chooser.value() == NULL ) {
		return;
	}

	char relname[FL_PATH_MAX];
	fl_filename_relative(relname,sizeof(relname),chooser.value());

	// Get rid of the .Nodes/type/ directory-name again
	std::string replace = std::string(relname);
	std::string prefix = fn_dir + "/";
	size_t fpos = replace.find(prefix);
	std::string replace2 = (fpos == std::string::npos) ? replace : replace.substr(fpos + prefix.length());

	FileName fn_pre, fn_jobnr, fn_post, fn_out;
	decomposePipelineSymlinkName(replace2, fn_pre, fn_jobnr, fn_post);
	fn_out = fn_pre + fn_jobnr + fn_post;

	inp->value(fn_out.c_str());
}

void GuiEntry::cb_menu(Fl_Widget* o, void* v) {
	GuiEntry* T=(GuiEntry*)v;
	T->cb_menu_i();
}


void GuiEntry::cb_menu_i()
{
	if (!create_scheduler_gui)
	{
		if (menu == NULL || inp == NULL) return;
		const Fl_Menu_Item* m = menu->mvalue();
		if (m == NULL || m->label() == NULL) return;
		// Set my own value
		inp->value(m->label());
		// In case this was a boolean that deactivates a group, do so:
		if (my_deactivate_group != NULL)
		{
			std::string myval = std::string(inp->value());
			if (myval.substr(0,2) == "$$")
				my_deactivate_group->activate();
			else if ((actually_activate && (strcmp(inp->value(), "Yes") == 0)) ||
				(!actually_activate && (strcmp(inp->value(), "No") == 0)))
				my_deactivate_group->deactivate();
			else
				my_deactivate_group->activate();
		}
	}
}

void GuiEntry::cb_slider(Fl_Widget* o, void* v) {

	GuiEntry* T=(GuiEntry*)v;
	T->cb_slider_i();
}


void GuiEntry::cb_slider_i() {
	static int recurse = 0;
	if ( recurse ) {
		return;
	} else {
		recurse = 1;
		std::string str = floatToString(slider->value());
		inp->value(str.c_str());
		slider->redraw();
		recurse = 0;
	}
}

void GuiEntry::cb_input(Fl_Widget* o, void* v) {
	GuiEntry* T=(GuiEntry*)v;
	T->cb_input_i();
}


void GuiEntry::cb_input_i() {
	static int recurse = 0;
	if ( recurse ) {
		return;
	} else {
		recurse = 1;

		if (!create_scheduler_gui) slider->value(fltkTextToFloat(inp->value()));         // pass input's value to slider
		recurse = 0;
	}
}




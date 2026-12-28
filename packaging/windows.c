// Launch the portable Python runtime with no terminal window. Forward --release
// unchanged so a downloaded MP-02 checkpoint can select its own directory.
#ifndef UNICODE
#define UNICODE
#endif
#include <windows.h>
#include <wchar.h>

int WINAPI wWinMain(HINSTANCE instance, HINSTANCE previous, PWSTR args, int show) {
    static wchar_t base[32768], exe[32768], command[32768];
    DWORD length = GetModuleFileNameW(NULL, base, 32768);
    if (!length || length >= 32768) goto fail;
    wchar_t *slash = wcsrchr(base, L'\\');
    if (!slash) goto fail;
    *slash = 0;
    if (swprintf(exe, 32768, L"%ls\\runtime\\pythonw.exe", base) < 0 ||
        swprintf(command, 32768, L"\"%ls\" -EsB -X utf8 \"%ls\\desktop.py\" \"%ls\\runtime\\python.exe\" %ls",
                 exe, base, base, args) < 0) goto fail;

    STARTUPINFOW start = { .cb = sizeof(start) };
    PROCESS_INFORMATION process = {0};
    SetEnvironmentVariableW(L"PYTHONHOME", NULL);
    SetEnvironmentVariableW(L"PYTHONPATH", NULL);
    SetEnvironmentVariableW(L"PYTHONNOUSERSITE", L"1");
    SetEnvironmentVariableW(L"PYTHONUTF8", L"1");
    if (!CreateProcessW(exe, command, NULL, NULL, FALSE, 0, NULL, NULL, &start, &process)) goto fail;
    CloseHandle(process.hThread);
    CloseHandle(process.hProcess);
    return 0;
fail:
    MessageBoxW(NULL, L"Could not start Manprot Harness. Extract the entire ZIP into a short local path.",
                L"Manprot Harness", MB_ICONERROR);
    return 1;
}

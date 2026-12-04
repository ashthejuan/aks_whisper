//! Windows Job Object that kills its processes when the last handle to it closes.
//!
//! The sidecar puts `llama-server` in one of these, and the job handle lives as long as the
//! `Sidecar`. If the app exits or crashes, Windows closes the handle and kills the server,
//! so it never outlives the app.

use std::os::windows::io::AsRawHandle;
use std::process::Child;

use windows::Win32::Foundation::{CloseHandle, HANDLE};
use windows::Win32::System::JobObjects::{
    AssignProcessToJobObject, CreateJobObjectW, JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE,
    JOBOBJECT_EXTENDED_LIMIT_INFORMATION, JobObjectExtendedLimitInformation,
    SetInformationJobObject,
};
use windows::core::PCWSTR;

/// An owned kill-on-close Job Object handle.
pub(crate) struct KillOnCloseJob(HANDLE);

// SAFETY: a job handle is a plain kernel handle; Win32 job calls are thread-safe.
unsafe impl Send for KillOnCloseJob {}
// SAFETY: as above; the handle is never mutated after creation.
unsafe impl Sync for KillOnCloseJob {}

impl KillOnCloseJob {
    /// Create an anonymous job with `JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE`.
    pub(crate) fn new() -> windows::core::Result<Self> {
        // SAFETY: no security attributes and no name; the returned handle is owned by `job`.
        let job = Self(unsafe { CreateJobObjectW(None, PCWSTR::null())? });
        let mut info = JOBOBJECT_EXTENDED_LIMIT_INFORMATION::default();
        info.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
        // SAFETY: `info` is a valid JOBOBJECT_EXTENDED_LIMIT_INFORMATION and the size matches.
        unsafe {
            SetInformationJobObject(
                job.0,
                JobObjectExtendedLimitInformation,
                std::ptr::from_ref(&info).cast(),
                std::mem::size_of::<JOBOBJECT_EXTENDED_LIMIT_INFORMATION>() as u32,
            )?;
        }
        Ok(job)
    }

    /// Put `child` in the job.
    pub(crate) fn assign(&self, child: &Child) -> windows::core::Result<()> {
        let process = HANDLE(child.as_raw_handle());
        // SAFETY: both handles are valid for the duration of the call; std's child handle
        // has PROCESS_SET_QUOTA and PROCESS_TERMINATE access.
        unsafe { AssignProcessToJobObject(self.0, process) }
    }
}

impl Drop for KillOnCloseJob {
    fn drop(&mut self) {
        // SAFETY: we own the handle and close it exactly once.
        unsafe {
            let _ = CloseHandle(self.0);
        }
    }
}

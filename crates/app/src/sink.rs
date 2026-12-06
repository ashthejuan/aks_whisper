//! The text sink handed to the pipeline: the platform [`Inserter`], with its typed errors
//! translated into core's [`InsertFailed`] so the pipeline can report why insertion failed.

use std::sync::Mutex;

use aks_core::{InsertFailed, InsertFailure, TextSink};
use aks_platform::{InsertError, InsertOptions, Inserter};

/// One insertion at a time across every [`AppSink`]: the pipeline's sink and a tray
/// re-paste each save, set and restore the clipboard, so overlapping runs would clobber
/// each other's text or restore the wrong clipboard.
static INSERTING: Mutex<()> = Mutex::new(());

/// [`Inserter`] adapter that classifies failures for [`aks_core::PipelineEvent::InsertFailed`].
pub struct AppSink(Inserter);

impl AppSink {
    pub fn new(opts: InsertOptions) -> Self {
        Self(Inserter::new(opts))
    }
}

/// Map a platform insertion error to core's classification (unknown errors pass through).
pub fn classify(err: anyhow::Error) -> anyhow::Error {
    let failure = match err.downcast_ref::<InsertError>() {
        Some(InsertError::SecureInput) => InsertFailure::SecureInput,
        Some(InsertError::NoAccessibility) => InsertFailure::NoAccessibility,
        None => return err,
    };
    anyhow::Error::new(InsertFailed(failure))
}

impl TextSink for AppSink {
    fn insert(&mut self, text: &str) -> anyhow::Result<()> {
        let _one = INSERTING.lock().unwrap_or_else(|e| e.into_inner());
        self.0.insert(text).map_err(classify)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn maps_platform_errors() {
        let e = classify(anyhow::Error::new(InsertError::NoAccessibility));
        assert_eq!(InsertFailure::classify(&e), InsertFailure::NoAccessibility);
        let e = classify(anyhow::Error::new(InsertError::SecureInput));
        assert_eq!(InsertFailure::classify(&e), InsertFailure::SecureInput);
        let e = classify(anyhow::anyhow!("other"));
        assert_eq!(
            InsertFailure::classify(&e),
            InsertFailure::Other("other".into())
        );
    }
}

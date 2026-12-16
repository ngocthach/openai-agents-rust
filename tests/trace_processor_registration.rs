//! Integrations can inspect the registered trace processors and remove their own, by identity,
//! without flushing or shutting them down.

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use openai_agents_sdk::tracing::provider::{
    DefaultTraceProvider, TraceProvider, default_processor,
};
use openai_agents_sdk::tracing::{Span, Trace, TracingProcessor};

#[derive(Debug, Default)]
struct Counting {
    shutdowns: AtomicUsize,
    flushes: AtomicUsize,
}

impl TracingProcessor for Counting {
    fn on_trace_start(&self, _trace: &Trace) {}
    fn on_trace_end(&self, _trace: &Trace) {}
    fn on_span_start(&self, _span: &Span) {}
    fn on_span_end(&self, _span: &Span) {}
    fn force_flush(&self) {
        self.flushes.fetch_add(1, Ordering::SeqCst);
    }
    fn shutdown(&self) {
        self.shutdowns.fetch_add(1, Ordering::SeqCst);
    }
}

fn ptr(processor: &Arc<dyn TracingProcessor>) -> *const () {
    Arc::as_ptr(processor) as *const ()
}

fn pointers(processors: &[Arc<dyn TracingProcessor>]) -> Vec<*const ()> {
    processors.iter().map(ptr).collect()
}

/// Python's `test_snapshot_and_remove_preserve_other_processors` and
/// `test_removal_uses_identity_and_removes_all_duplicates`.
#[test]
fn processors_are_listed_in_order_and_removed_by_identity() {
    let provider = DefaultTraceProvider::new();
    let default: Arc<dyn TracingProcessor> = default_processor();
    assert_eq!(
        pointers(&provider.get_processors().unwrap()),
        [ptr(&default)],
        "the default exporter is registered until replaced"
    );

    let first = Arc::new(Counting::default());
    let second = Arc::new(Counting::default());
    let first_dyn: Arc<dyn TracingProcessor> = first.clone();
    let second_dyn: Arc<dyn TracingProcessor> = second.clone();
    provider.add_processor(first_dyn.clone());
    provider.add_processor(second_dyn.clone());
    provider.add_processor(first_dyn.clone());
    let snapshot = provider.get_processors().unwrap();
    assert_eq!(
        pointers(&snapshot),
        [
            ptr(&default),
            ptr(&first_dyn),
            ptr(&second_dyn),
            ptr(&first_dyn)
        ]
    );

    // Every registration of that instance goes; an equal but distinct instance stays.
    provider.remove_processor(&first_dyn).unwrap();
    assert_eq!(
        pointers(&provider.get_processors().unwrap()),
        [ptr(&default), ptr(&second_dyn)]
    );
    assert_eq!(snapshot.len(), 4, "an earlier snapshot is unchanged");
    assert_eq!(
        first.shutdowns.load(Ordering::SeqCst),
        0,
        "removal does not shut down"
    );
    assert_eq!(
        first.flushes.load(Ordering::SeqCst),
        0,
        "removal does not flush"
    );

    // A processor that is not registered is ignored.
    let stranger: Arc<dyn TracingProcessor> = Arc::new(Counting::default());
    provider.remove_processor(&stranger).unwrap();
    provider.remove_processor(&default).unwrap();
    assert_eq!(
        pointers(&provider.get_processors().unwrap()),
        [ptr(&second_dyn)]
    );

    // A snapshot restores the registrations it was taken from.
    provider.set_processors(snapshot.clone());
    assert_eq!(
        pointers(&provider.get_processors().unwrap()),
        pointers(&snapshot)
    );
}

/// The default exporter can be removed before anything else was registered.
#[test]
fn the_default_exporter_can_be_removed_on_its_own() {
    let provider = DefaultTraceProvider::new();
    let default: Arc<dyn TracingProcessor> = default_processor();
    provider.remove_processor(&default).unwrap();
    assert!(provider.get_processors().unwrap().is_empty());
}

/// A custom provider that does not opt in reports that it cannot inspect or remove.
#[test]
fn a_custom_provider_must_opt_in() {
    #[derive(Debug)]
    struct Minimal;
    impl TraceProvider for Minimal {
        fn is_disabled(&self) -> bool {
            false
        }
        fn set_disabled(&self, _disabled: bool) {}
        fn set_processors(&self, _processors: Vec<Arc<dyn TracingProcessor>>) {}
        fn add_processor(&self, _processor: Arc<dyn TracingProcessor>) {}
        fn on_trace_start(&self, _trace: &Trace) {}
        fn on_trace_end(&self, _trace: &Trace) {}
        fn on_span_start(&self, _span: &Span) {}
        fn on_span_end(&self, _span: &Span) {}
    }
    let error = Minimal.get_processors().unwrap_err();
    assert!(
        error
            .to_string()
            .contains("does not support processor inspection"),
        "{error}"
    );
    let processor: Arc<dyn TracingProcessor> = Arc::new(Counting::default());
    let error = Minimal.remove_processor(&processor).unwrap_err();
    assert!(
        error
            .to_string()
            .contains("does not support processor removal"),
        "{error}"
    );
}

/// The crate-level functions act on the installed provider.
#[test]
fn the_global_functions_inspect_and_remove_registrations() {
    let processor: Arc<dyn TracingProcessor> = Arc::new(Counting::default());
    openai_agents_sdk::add_trace_processor(processor.clone());
    let listed = openai_agents_sdk::get_trace_processors().unwrap();
    assert_eq!(listed.last().map(ptr), Some(ptr(&processor)));

    openai_agents_sdk::remove_trace_processor(&processor).unwrap();
    let listed = openai_agents_sdk::get_trace_processors().unwrap();
    assert!(!pointers(&listed).contains(&ptr(&processor)));
}

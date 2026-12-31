/// The calls that only a scheduler with batches makes, for a test session that has no such
/// scheduler. Each of them fails the test.
macro_rules! no_batches {
    () => {
        fn shape(&self) -> Option<coral_runtime_requests::StepSchemaWire> {
            unreachable!("no batch is sent here")
        }

        fn propose(
            &mut self,
            _: &coral_runtime_requests::PassWire,
        ) -> Result<coral_runtime_requests::InvocationIdWire, coral_runtime_requests::CallErrWire> {
            unreachable!("no batch is sent here")
        }

        fn proposals(&self, _: coral_runtime_requests::InvocationIdWire) -> Option<Vec<u8>> {
            unreachable!("no batch is sent here")
        }

        fn wait_for(
            &mut self,
            _: coral_runtime_requests::InvocationIdWire,
        ) -> Result<(), coral_runtime_requests::CallErrWire> {
            unreachable!("no batch is sent here")
        }

        fn try_wait_for(
            &mut self,
            _: coral_runtime_requests::InvocationIdWire,
        ) -> Result<bool, coral_runtime_requests::CallErrWire> {
            unreachable!("no batch is sent here")
        }

        fn fitting(&self, _: &[u32]) -> usize {
            unreachable!("no batch is sent here")
        }

        fn can_reserve(&self, _: coral_runtime_requests::ReqIdWire) -> bool {
            unreachable!("no batch is sent here")
        }

        fn input_token_count(&self, _: coral_runtime_requests::StepIdWire) -> Option<u64> {
            unreachable!("no batch is sent here")
        }

        fn max_places(&self, _: coral_runtime_requests::StepIdWire) -> Option<u64> {
            unreachable!("no batch is sent here")
        }

        fn drop_step(
            &mut self,
            _: coral_runtime_requests::StepIdWire,
        ) -> Result<(), coral_runtime_requests::CallErrWire> {
            unreachable!("no batch is sent here")
        }
    };
}

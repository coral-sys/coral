//! **What the whole check of a start says of a deployment with one wrong launch**: that nobody
//! refuses it, that its plans' own check does, or that a launch of it is not one of the target's
//! kernels as this plan has to launch it. Each case stands beside the right deployment, which
//! opens.
use crate::made_up;
use crate::moved::{every_unit, one_unit, origin, pointers, MovedTo};
use coral_plan_ir::data::DeploymentData;
use coral_plan_ir::model::ModelData;
use coral_plan_ir::refusal::{Refusal, Rule};
use coral_plan_dataflow::served_library::ServedLibrary;
use coral_plan_verifier::from_wire::origins_of;
use coral_plan_verifier::verify::verify_deployment;
use coral_plan_schema::origin::DeclarationOriginWire;
use std::marker::PhantomData;

/// The answer to a deployment.
#[derive(Clone, Debug, PartialEq)]
pub enum StartAnswer {
    /// It opens.
    Opens,
    /// The check of its plans refuses it, which knows no kernel of the target.
    NotAPlan(Refusal),
    /// Its plans pass, and a launch of it is none that the target's kernels have for this step.
    NotTheKernels(Refusal),
}

/// The check of a start of one model with the kernels that `L` names, beside a deployment that is
/// right.
pub struct Admission<'a, L> {
    model: &'a ModelData,
    right: &'a DeploymentData,
    origins: Vec<Option<DeclarationOriginWire>>,
    library: PhantomData<L>,
}

impl<'a, L: ServedLibrary> Admission<'a, L> {
    /// For `model`, whose plans `right` are, with the kernels made up for a test: they are declared
    /// as `right` launches them.
    ///
    /// # Errors
    /// `right` does not open.
    pub fn of(model: &'a ModelData, right: &'a DeploymentData) -> Result<Self, String> {
        Self::with_origins(model, right, made_up::origins(right)?)
    }

    /// For `model`, whose plans `right` are, each contract with its origin among the kernels of
    /// `L`.
    ///
    /// # Errors
    /// `right` does not open.
    pub fn with_origins(
        model: &'a ModelData,
        right: &'a DeploymentData,
        origins: Vec<Option<DeclarationOriginWire>>,
    ) -> Result<Self, String> {
        let one = Admission {
            model,
            right,
            origins,
            library: PhantomData,
        };
        match one.says(right) {
            StartAnswer::Opens => Ok(one),
            why => Err(format!("the right deployment is refused: {why:?}")),
        }
    }

    /// What a start says of `d`, whose contracts have the origins of the right ones.
    #[must_use]
    pub fn says(&self, d: &DeploymentData) -> StartAnswer {
        self.says_with_origins(d, self.origins.clone())
    }

    /// **What a start says where unit `at` alone, by its plan and its place there, has `to(b)` in
    /// the place of each buffer `b`**, with its origin moved alike: so it is one of the target's
    /// kernels still.
    #[must_use]
    pub fn says_of_one(&self, at: (usize, usize), to: MovedTo<'_>) -> StartAnswer {
        let mut origins = self.origins.clone();
        let own = self.right.plans[at.0].units[at.1].contract.0 as usize;
        origins.push(origins[own].as_ref().map(|o| origin(o, to)));
        self.says_with_origins(&one_unit(self.right, at, to), origins)
    }

    /// What a start says where the launches of that unit alone are handed `to(b)` for each buffer
    /// `b`, and nothing else is changed.
    #[must_use]
    pub fn says_of_pointers(&self, at: (usize, usize), to: MovedTo<'_>) -> StartAnswer {
        let mut origins = self.origins.clone();
        origins.push(origins[self.right.plans[at.0].units[at.1].contract.0 as usize].clone());
        self.says_with_origins(&pointers(self.right, at, to), origins)
    }

    /// The same with every unit of every plan moved, and what holds before a step and after it.
    #[must_use]
    pub fn says_of_all(&self, to: MovedTo<'_>) -> StartAnswer {
        let moved = |o: &Option<DeclarationOriginWire>| o.as_ref().map(|o| origin(o, to));
        self.says_with_origins(
            &every_unit(self.right, to),
            self.origins.iter().map(moved).collect(),
        )
    }

    fn says_with_origins(
        &self,
        d: &DeploymentData,
        origins: Vec<Option<DeclarationOriginWire>>,
    ) -> StartAnswer {
        match verify_deployment::<L>(self.model, d, &origins_of(origins)).err() {
            None => StartAnswer::Opens,
            Some(
                why @ Refusal::Failed {
                    rule: Rule::KernelDeclared,
                    ..
                },
            ) => StartAnswer::NotTheKernels(why),
            Some(why) => StartAnswer::NotAPlan(why),
        }
    }

    /// Refuses the test unless `d` is refused for its launches alone.
    ///
    /// # Errors
    /// What a start says of it instead, after `what`.
    pub fn not_the_kernels(&self, what: &str, d: &DeploymentData) -> Result<Refusal, String> {
        match self.says(d) {
            StartAnswer::NotTheKernels(why) => Ok(why),
            other => Err(format!("{what}: {other:?}")),
        }
    }
}

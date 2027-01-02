//! **One name of the command for several applications**, each for its own number of GPUs. This is
//! the one place that looks from a number of GPUs to an application.
use coral_server_startup::Application;
use coral_server_command::{
    HashOf, NotServed, ServeTarget, Options, OutsidePlugin, Pinned, OpenedServer, Say, TableFile,
};
use std::path::Path;

/// Applications of one name on one card, the smallest number of GPUs first. It opens nothing
/// itself: each call goes to one of them.
pub struct ByGpus(&'static [&'static Application]);

impl ByGpus {
    /// `of`, under the name that they share. As it compiles: there is one, no number of GPUs is
    /// there twice, and none has a stand-in, since the command is told of those before it knows the
    /// GPUs.
    #[must_use]
    pub const fn new(of: &'static [&'static Application]) -> ByGpus {
        assert!(!of.is_empty(), "no application");
        let (mut at, mut below) = (0, 0);
        while at < of.len() {
            assert!(
                of[at].config.world.gpus > below,
                "their numbers of GPUs rise"
            );
            assert!(of[at].stand_ins.is_empty(), "one of them has a stand-in");
            below = of[at].config.world.gpus;
            at += 1;
        }
        ByGpus(of)
    }

    /// The one for as many GPUs as `--gpus` names, one without it. Refused: a number that none of
    /// them serves on, in the words of an application.
    fn asked(&self, options: &Options<'_>) -> Result<&'static Application, String> {
        let list = options.get("--gpus").unwrap_or("0");
        let named = list.split(',').count();
        self.0
            .iter()
            .copied()
            .find(|a| a.config.world.gpus == named)
            .ok_or_else(|| {
                let on: Vec<String> = self
                    .0
                    .iter()
                    .map(|a| a.config.world.gpus.to_string())
                    .collect();
                format!(
                    "--gpus {list}: the {} target serves on {} GPUs",
                    self.0[0].card.device_noun,
                    on.join(" or ")
                )
            })
    }

    /// The one for the most GPUs. It takes every option that another one takes: a start on fewer
    /// has no use for the files of several, and does not refuse them.
    fn largest(&self) -> &'static Application {
        self.0[self.0.len() - 1]
    }
}

impl ServeTarget for ByGpus {
    fn name(&self) -> &'static str {
        self.0[0].name
    }

    fn stand_ins(&self) -> &'static [&'static str] {
        &[]
    }

    fn rules(&self) -> Vec<&'static str> {
        self.largest().rules()
    }

    fn outside_plugins(&self) -> Vec<OutsidePlugin<'_>> {
        let mut all = Vec::new();
        for app in self.0 {
            for plugin in app.outside_plugins() {
                if !all.contains(&plugin) {
                    all.push(plugin);
                }
            }
        }
        all
    }

    fn options(&self) -> Vec<&'static str> {
        self.largest().options()
    }

    fn flags(&self) -> Vec<&'static str> {
        self.largest().flags()
    }

    fn first_line(&self, options: &Options<'_>) -> Result<Option<String>, String> {
        self.asked(options)?.first_line(options)
    }

    fn switches(&self) -> Vec<String> {
        self.largest().switches()
    }

    fn find_device(&self, options: &Options<'_>, say: &mut Say<'_>) -> Result<(), String> {
        self.asked(options)?.find_device(options, say)
    }

    fn sha256(&self) -> HashOf {
        self.largest().sha256()
    }
    fn file_digest(&self) -> HashOf {
        self.largest().file_digest()
    }

    fn tables(&self, dir: &Path) -> Result<Vec<TableFile>, String> {
        self.largest().tables(dir)
    }

    fn open(
        &self,
        checkpoint: &Pinned,
        options: &Options<'_>,
        say: &mut Say<'_>,
    ) -> Result<Box<dyn OpenedServer>, NotServed> {
        self.asked(options)?.open(checkpoint, options, say)
    }
}
